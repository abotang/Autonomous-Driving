"""Device selection and a small numerical check for PyTorch HIP installations.

Do not import torch just to render the controller. All runtime probing happens in
a worker process after the user selects a task.
"""
import os
from pathlib import Path
import sys

DEVICES = ("auto", "rocm", "cpu")


def default_device():
    fallback = "rocm" if Path(sys.prefix).name == ".venv-rocm" else "auto"
    return os.environ.get("ROADLAB_DEVICE", fallback)


def resolve_device(requested, torch):
    """Choose the 9070 GRE ahead of integrated graphics on multi-GPU hosts."""
    if requested not in DEVICES:
        raise ValueError(f"不支持的设备 {requested!r}，可选 auto、rocm、cpu")
    hip = getattr(torch.version, "hip", None)
    if requested == "rocm" and not hip:
        raise RuntimeError("当前 PyTorch 没有 HIP 支持。请用 bash start-rocm.sh 创建独立的 ROCm 环境。")
    result = dict(requested=requested, backend="cpu", device="cpu", name="CPU",
                  torch=str(torch.__version__), hip=hip, vram_gib=None)
    if requested == "cpu":
        return result
    if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
        if requested == "rocm":
            raise RuntimeError("ROCm 未发现可用 GPU。请检查 rocminfo、/dev/kfd、/dev/dri/renderD*、"
                               "当前用户的 render/video 组及 ROCR_VISIBLE_DEVICES。拒绝回退到 CPU。")
        return result

    # PyTorch represents both HIP and CUDA devices with torch.device('cuda:N').
    adapters = [torch.cuda.get_device_properties(i) for i in range(torch.cuda.device_count())]
    index = max(range(len(adapters)), key=lambda i: (
        "9070 GRE" in adapters[i].name.upper(), adapters[i].total_memory))
    gpu = adapters[index]
    torch.cuda.set_device(index)
    result.update(backend="rocm" if hip else "cuda", device=f"cuda:{index}", name=gpu.name,
                  vram_gib=round(gpu.total_memory / 2**30, 2),
                  arch=getattr(gpu, "gcnArchName", None))
    return result


def announce(info):
    print(f"PyTorch {info['torch']} | {info['backend'].upper()} | {info['device']} | {info['name']}",
          flush=True)
    if info["backend"] != "cpu":
        print(f"显存 {info['vram_gib']} GiB · HIP {info['hip'] or '—'} · 架构 {info.get('arch') or '—'}",
              flush=True)
    elif info["requested"] == "auto":
        print("自动模式未检测到加速设备，本次使用 CPU。", flush=True)


def check_policy(model, info):
    # SB3 may fall back to CPU if an accelerator is unavailable. Check actual tensors.
    expected = info["device"]
    actual = {str(p.device) for p in model.policy.parameters()}
    if actual != {expected}:
        raise RuntimeError(f"PPO 参数设备不符，预期 {expected}，实际 {sorted(actual)}")
    print(f"PPO 参数已验证 · {info['backend'].upper()} · {expected}", flush=True)


def doctor(torch, info):
    """Exercise the linear, convolution and gradient kernels used by the policies."""
    device = info["device"]
    x = torch.ones((4, 3, 64, 96), device=device, requires_grad=True)
    w = torch.ones((8, 3, 8, 8), device=device, requires_grad=True)
    v = torch.ones((8, 2), device=device, requires_grad=True)
    z = torch.nn.functional.conv2d(x, w, stride=4).mean(dim=(2, 3)) @ v
    z.mean().backward()
    if device != "cpu":
        torch.cuda.synchronize(device)
    if not torch.allclose(z, torch.full_like(z, 1536.)):
        raise RuntimeError("卷积或矩阵乘法结果异常")
    for t in (x, w, v):
        if (str(t.device) != device or t.grad is None or not torch.isfinite(t.grad).all().item()
                or t.grad.abs().max().item() == 0):
            raise RuntimeError("设备或反向梯度校验失败")
    print("设备自检通过 · 卷积、矩阵乘法、反向传播。未更新模型权重。", flush=True)
