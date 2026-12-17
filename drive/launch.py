"""Prepare the official AirSimNH build and launch it with this project's settings."""

from __future__ import annotations

import argparse
from http.client import HTTPException
import json
import os
import shutil
import socket
import stat
import subprocess
import sys
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path, PureWindowsPath


ROOT = Path(__file__).resolve().parents[1]
SIMULATOR = ROOT / "simulator"
SETTINGS = ROOT / "configs" / "settings.json"
ENDPOINT = ("127.0.0.1", 41451)
RELEASES = {
    "win32": ("v1.8.1-windows", 1_709_782_828, ".exe"),
    "linux": ("v1.8.1", 2_110_059_210, ".sh"),
}
MIB = 1024 * 1024


def _ready() -> bool:
    """Probe AirSim via its read-only MessagePack-RPC ping, not just TCP."""
    try:
        sock = socket.create_connection(ENDPOINT, timeout=1.5)
    except OSError:
        return False
    with sock:
        # [request, id=1, "ping", []] -> [response, id=1, nil, true]
        try:
            sock.sendall(b"\x94\x00\x01\xa4ping\x90")
            with sock.makefile("rb") as stream:
                if stream.read(5) == b"\x94\x01\x01\xc0\xc3":
                    return True
        except OSError as exc:
            raise RuntimeError("本机 41451 端口无有效响应，请确认 AirSim 已加载完成。") from exc
    raise RuntimeError("本机 41451 端口已被占用，但未收到 AirSim 的 ping 响应。")


def _check_size(path: Path, expected: int) -> None:
    actual = path.stat().st_size
    if actual != expected:
        raise RuntimeError(
            f"{path.name} 大小不符，实际 {actual:,} 字节，当前平台应为 {expected:,} 字节。"
            "请检查下载是否完整、Windows 和 Linux 版本是否选对。"
        )


def _download(url: str, target: Path, expected: int) -> None:
    """Write only inside a fresh temporary directory during download."""
    print(f"正在下载 {url}", flush=True)
    last = -1
    with urllib.request.urlopen(url, timeout=60) as response, target.open("xb") as output:
        if not response.geturl().startswith("https://"):
            raise RuntimeError("AirSimNH 下载地址必须使用 HTTPS。")
        while chunk := response.read(MIB):
            output.write(chunk)
            size = output.tell()
            if size > expected:
                raise RuntimeError("下载超过官方安装包大小，已停止。")
            percent = 100 * size // expected
            if percent != last:
                print(f"\rAirSimNH {percent:3d}%  {size / MIB:.1f} / {expected / MIB:.1f} MiB",
                      end="", flush=True)
                last = percent
    print()
    _check_size(target, expected)


def _extract(archive: Path, stage: Path) -> None:
    """Unpack regular files only into a clean staging directory, verifying ZIP CRCs."""
    with zipfile.ZipFile(archive) as zf:
        required = sum(item.file_size for item in zf.infolist())
        if required > 16 * 1024 * MIB or len(zf.infolist()) > 100_000:
            raise RuntimeError("AirSimNH 压缩包展开后过大，请检查来源。")
        if required > shutil.disk_usage(stage).free:
            raise RuntimeError(f"解压 AirSimNH 还需约 {required / MIB:.0f} MiB 可用空间。")
        print("正在解压并逐文件检查 ZIP 校验码…", flush=True)
        for item in zf.infolist():
            # Check both path syntaxes even when preparing the package on Linux.
            name = item.filename.replace("\\", "/")
            parts = name.removesuffix("/").split("/")
            mode = item.external_attr >> 16
            kind = stat.S_IFMT(mode)
            if (PureWindowsPath(name).anchor or ":" in name
                    or any(not part or part.endswith((" ", ".")) or PureWindowsPath(part).is_reserved()
                           for part in parts)
                    or kind not in (0, stat.S_IFREG, stat.S_IFDIR)):
                raise RuntimeError(f"压缩包包含不安全的路径或链接 {item.filename!r}")
            dest = stage.joinpath(*parts)
            if item.is_dir():
                dest.mkdir(parents=True, exist_ok=True)
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(item) as src, dest.open("xb") as out:
                shutil.copyfileobj(src, out, MIB)
                if out.tell() != item.file_size:
                    raise zipfile.BadZipFile(item.filename)
            if sys.platform == "linux" and (
                mode & 0o111 or dest.suffix == ".sh"
                or ("/Binaries/Linux/" in "/" + name and not dest.suffix)
            ):
                dest.chmod(0o755)


def _launcher(folder: Path, extension: str) -> Path:
    """Prefer the UE launcher over shipping binaries and prerequisite installers."""
    candidates = []
    for path in folder.rglob("*"):
        if path.suffix.lower() != extension or not path.is_file():
            continue
        relative = path.relative_to(folder)
        if any(part.lower() in ("engine", "__macosx", "prereqs") for part in relative.parts):
            continue
        if path.is_symlink() or not path.resolve().is_relative_to(folder.resolve()):
            continue
        rank = (path.stem.lower() != "airsimnh", len(relative.parts))
        candidates.append((rank, path))
    candidates.sort()
    if not candidates or (len(candidates) > 1 and candidates[0][0] == candidates[1][0]):
        raise RuntimeError(f"无法在 {folder} 中确定启动程序，请用 AIRSIM_EXE 指定 {extension} 文件。")
    return candidates[0][1]


def _prepare() -> Path:
    if sys.platform not in RELEASES:
        raise RuntimeError("AirSimNH 预编译包只支持 Windows 或 Linux x86-64。")
    tag, expected, extension = RELEASES[sys.platform]
    custom = os.environ.get("AIRSIM_EXE")
    if custom:
        path = Path(custom).expanduser().resolve()
        if not path.is_file() or path.suffix.lower() != extension:
            raise RuntimeError(f"AIRSIM_EXE 应指向本机的 {extension} 启动文件，当前路径为 {path}")
        return path

    SIMULATOR.mkdir(exist_ok=True)
    folder = SIMULATOR / "AirSimNH"
    if folder.exists():
        return _launcher(folder, extension)

    archive = SIMULATOR / "AirSimNH.zip"
    url = f"https://github.com/microsoft/AirSim/releases/download/{tag}/AirSimNH.zip"
    with tempfile.TemporaryDirectory(prefix=".airsim-", dir=SIMULATOR) as tmp:
        stage = Path(tmp) / "unpacked"
        stage.mkdir()
        source = archive
        if not archive.exists():
            source = Path(tmp) / "download.zip"
            try:
                _download(url, source, expected)
            except (OSError, EOFError, HTTPException, RuntimeError) as exc:
                raise RuntimeError(
                    f"下载 AirSimNH 失败（{exc}）。可手动从 {url} 下载并保存为 {archive}。"
                ) from exc
        _check_size(source, expected)
        try:
            _extract(source, stage)
        except zipfile.BadZipFile as exc:
            raise RuntimeError(f"AirSimNH ZIP 校验失败，请从 {url} 重新获取完整安装包。") from exc
        relative = _launcher(stage, extension).relative_to(stage)
        if source != archive:
            # Atomic, no-clobber publication. Both paths are on the same filesystem.
            if os.name == "nt":
                source.rename(archive)
            else:
                os.link(source, archive)
        if folder.exists():
            raise RuntimeError(f"{folder} 已存在，未覆盖。请确认没有其他安装进程。")
        stage.rename(folder)
    return folder / relative


def _start(exe: Path) -> subprocess.Popen:
    settings = SETTINGS.resolve()
    config = json.loads(settings.read_text(encoding="utf-8-sig"))
    if (config.get("LocalHostIp") != ENDPOINT[0] or config.get("ApiServerPort", 41451) != ENDPOINT[1]
            or config.get("RpcEnabled", True) is not True or config.get("SimMode") != "Car"):
        raise RuntimeError(f"请检查 {settings}，必须使用 Car 模式并仅在 127.0.0.1:41451 开启 RPC。")
    # UE4 expects quotes around the value after '=', including paths with spaces.
    if sys.platform == "win32":
        args = f'"{exe}" -settings="{settings}" -windowed -ResX=1280 -ResY=720'
    else:
        args = [str(exe), f"-settings={settings}", "-windowed", "-ResX=1280", "-ResY=720"]
        if not os.access(exe, os.X_OK):
            args.insert(0, "/bin/sh")
    SIMULATOR.mkdir(exist_ok=True)
    # The game may outlive this command. Do not keep any parent console pipes open.
    with tempfile.NamedTemporaryFile(dir=SIMULATOR, prefix="launch-", suffix=".log", delete=False) as log:
        print(f"正在启动 {exe}，配置文件为 {settings}\n启动日志 {log.name}", flush=True)
        return subprocess.Popen(
            args, cwd=exe.parent, shell=False, stdin=subprocess.DEVNULL,
            stdout=log, stderr=subprocess.STDOUT, close_fds=True,
            start_new_session=sys.platform == "linux",
        )


def ensure_airsim() -> None:
    """Reuse the local AirSim server or prepare and start a new simulator."""
    if _ready():
        return
    if sys.platform == "linux" and os.geteuid() == 0:
        raise RuntimeError("Unreal Engine 不允许 root 启动，请使用普通桌面用户运行，避免 sudo。")
    exe = _prepare()
    if _ready():
        return
    process = _start(exe)
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        if _ready():
            return
        # Some packaged UE launchers exit successfully after spawning the game.
        code = process.poll()
        if code not in (None, 0):
            raise RuntimeError(f"AirSimNH 启动失败（退出码 {code}），请检查显卡驱动与桌面环境。")
        time.sleep(1)
    raise RuntimeError(
        "等待本机 AirSim RPC 127.0.0.1:41451 超过 180 秒。"
        "请检查窗口提示、显卡驱动和 configs/settings.json。等场景加载完成后可以重试。"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="准备或启动本地 AirSimNH 地面汽车仿真")
    parser.add_argument("--download-only", action="store_true", help="只准备和解压模拟器，不启动")
    args = parser.parse_args()
    try:
        if args.download_only:
            print(f"模拟器已就绪  {_prepare()}")
        else:
            ensure_airsim()
            print("本地 AirSim RPC 已就绪  127.0.0.1:41451")
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"AirSimNH  {exc}\n")


if __name__ == "__main__":
    main()
