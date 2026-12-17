"""Offline tests for the launcher. No simulator, socket, network or subprocess."""

import io
import os
from pathlib import Path
import stat
import tempfile
import unittest
from unittest.mock import MagicMock, patch
import zipfile

from drive import launch


class LaunchTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.archive = self.root / "AirSimNH.zip"
        self.target = self.root / "AirSimNH"
        for stub in (
            patch.object(launch, "SIMULATOR", self.root),
            patch.object(launch.sys, "stdout", io.StringIO()),
            patch.dict(os.environ, {"AIRSIM_EXE": ""}),
            patch.object(launch.urllib.request, "urlopen", side_effect=AssertionError("network")),
            patch.object(launch.subprocess, "Popen", side_effect=AssertionError("subprocess")),
            patch.object(launch.socket, "create_connection", side_effect=AssertionError("socket")),
        ):
            stub.start()
            self.addCleanup(stub.stop)

    def test_manual_archive_extraction_and_reuse(self):
        with zipfile.ZipFile(self.archive, "w") as zf:
            zf.writestr("WindowsNoEditor/City.exe", b"mock")
            zf.writestr("WindowsNoEditor/Engine/Binaries/Prereqs.exe", b"ignore")
        release = ("test", self.archive.stat().st_size, ".exe")
        with patch.dict(launch.RELEASES, {launch.sys.platform: release}):
            exe = launch._prepare()
            self.assertEqual(exe, self.target / "WindowsNoEditor" / "City.exe")
            self.assertEqual(exe.read_bytes(), b"mock")
            self.assertEqual(launch._prepare(), exe)

    def test_linux_release_offline(self):
        fake = io.BytesIO()
        with zipfile.ZipFile(fake, "w") as zf:
            zf.writestr("LinuxNoEditor/AirSimNH.sh", b"stub")
            zf.writestr("LinuxNoEditor/AirSimNH/Binaries/Linux/AirSimNH", b"elf")
        data = fake.getvalue()
        fake.seek(0)
        url = "https://github.com/microsoft/AirSim/releases/download/v1.8.1/AirSimNH.zip"
        fake.geturl = lambda: url
        with patch.object(launch.sys, "platform", "linux"), \
                patch.dict(launch.RELEASES, {"linux": ("v1.8.1", len(data), ".sh")}), \
                patch.object(launch.urllib.request, "urlopen", return_value=fake) as opener:
            exe = launch._prepare()
            self.assertEqual(exe.name, "AirSimNH.sh")
            self.assertEqual(self.archive.read_bytes(), data)
            opener.assert_called_once_with(url, timeout=60)
            if os.name == "posix":
                self.assertTrue(os.access(exe, os.X_OK))
                self.assertTrue(os.access(exe.parent / "AirSimNH/Binaries/Linux/AirSimNH", os.X_OK))

    def test_bad_size_or_crc_never_publishes(self):
        with zipfile.ZipFile(self.archive, "w") as zf:
            zf.writestr("AirSimNH.sh", b"content")
        damaged = self.archive.read_bytes().replace(b"content", b"corrupt")
        self.archive.write_bytes(damaged)
        for size in (len(damaged) + 1, len(damaged)):
            with patch.dict(launch.RELEASES, {launch.sys.platform: ("test", size, ".sh")}):
                with self.assertRaises(RuntimeError):
                    launch._prepare()
            self.assertFalse(self.target.exists())
            self.assertEqual(self.archive.read_bytes(), damaged)

    def test_reject_traversal_and_symlinks(self):
        self.target.mkdir()
        link = zipfile.ZipInfo("link")
        link.external_attr = (stat.S_IFLNK | 0o777) << 16
        for name in ("../escape", r"..\escape", r"C:\escape", "/escape", "file:stream", link):
            with self.subTest(name=name), zipfile.ZipFile(self.archive, "w") as zf:
                zf.writestr(name, b"escape")
            with self.assertRaises(RuntimeError):
                launch._extract(self.archive, self.target)
        self.assertFalse((self.root / "escape").exists())

    def test_existing_server_needs_no_archive(self):
        sock = MagicMock()
        sock.makefile.return_value = io.BytesIO(b"\x94\x01\x01\xc0\xc3")
        with patch.object(launch.socket, "create_connection", return_value=sock) as connect:
            launch.ensure_airsim()
            connect.assert_called_once_with(("127.0.0.1", 41451), timeout=1.5)
            sock.sendall.assert_called_once_with(b"\x94\x00\x01\xa4ping\x90")
        self.assertFalse(self.archive.exists())

    def test_startup_timeout(self):
        with patch.object(launch, "_ready", return_value=False), \
                patch.object(launch, "_prepare", return_value=self.root / "fake"), \
                patch.object(launch, "_start"), \
                patch.object(launch.os, "geteuid", return_value=1000, create=True), \
                patch.object(launch.time, "monotonic", side_effect=[0, 181]):
            with self.assertRaisesRegex(RuntimeError, "180"):
                launch.ensure_airsim()

    def test_refuse_public_address(self):
        config = self.root / "settings.json"
        config.write_text('{"SimMode":"Car","LocalHostIp":"0.0.0.0"}', encoding="utf-8")
        with patch.object(launch, "SETTINGS", config):
            with self.assertRaisesRegex(RuntimeError, "127.0.0.1"):
                launch._start(self.root / "AirSimNH.exe")

    def test_custom_exe_and_local_config(self):
        path = self.root / ("My City" + launch.RELEASES[launch.sys.platform][2])
        path.write_bytes(b"mock")
        with patch.dict(os.environ, {"AIRSIM_EXE": str(path)}), patch.object(launch.subprocess, "Popen") as popen:
            launch._start(launch._prepare())
            args, kwargs = popen.call_args
            command = args[0] if isinstance(args[0], str) else " ".join(args[0])
            self.assertIn(str(path.resolve()), command)
            self.assertIn(f"-settings={launch.SETTINGS.resolve()}", command.replace('"', ""))
            self.assertEqual(kwargs["cwd"], self.root)
            self.assertFalse(kwargs["shell"])
            self.assertEqual(kwargs["stdin"], launch.subprocess.DEVNULL)
            self.assertEqual(kwargs["stderr"], launch.subprocess.STDOUT)
            self.assertEqual(Path(kwargs["stdout"].name).parent, self.root)


if __name__ == "__main__":
    unittest.main()
