"""CUDA operations for index-free visibility processing and dense Adam."""

import ctypes as ct
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import torch


@lru_cache(maxsize=None)
def _library(device):
    source = Path(__file__).with_name("cuda") / "ops.cu"
    home = os.environ.get("CUDA_HOME")
    nvcc = shutil.which(str(Path(home) / "bin" / "nvcc") if home else "nvcc")
    if not nvcc:
        raise RuntimeError("nvcc not found. Set CUDA_HOME to the CUDA toolkit directory.")

    major, minor = torch.cuda.get_device_capability(device)
    flags = ["-O3", f"-arch=sm_{major}{minor}", "--shared", "-Xcompiler", "-fPIC"]
    version = subprocess.check_output([nvcc, "--version"])
    key = hashlib.sha256(source.read_bytes() + version + repr(flags).encode()).hexdigest()
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "daresplat"
    target = cache / f"ops-{key}.so"
    if not target.is_file():
        cache.mkdir(mode=0o700, parents=True, exist_ok=True)
        # Concurrent jobs can only load a completely compiled binary.
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            output = Path(tmp) / "ops.so"
            subprocess.run([nvcc, *flags, str(source), "-o", str(output)], check=True)
            os.replace(output, target)

    lib = ct.CDLL(str(target.resolve()))
    lib.ivp.argtypes = [ct.c_int] + [ct.c_void_p] * 7
    lib.dense_adam.argtypes = [ct.c_int] + [ct.c_void_p] * 4 + [ct.c_float] * 3 + [ct.c_void_p]
    lib.ivp.restype = lib.dense_adam.restype = ct.c_char_p
    return lib


def load_kernels():
    """Prepare both kernels on the active GPU before starting the training timer."""
    if not torch.cuda.is_available():
        raise RuntimeError("DARESplat requires a CUDA-enabled PyTorch build and a visible GPU.")
    return _library(torch.cuda.current_device())


@torch.no_grad()
def update_statistics(model, radii, gradient):
    """Update FastGS statistics in place from the rasterizer's [N, 4] gradient."""
    stream = torch.cuda.current_stream()
    n = radii.numel()
    outputs = (
        model.max_radii2D,
        model.xyz_gradient_accum,
        model.xyz_gradient_accum_abs,
        model.denom,
    )
    if (
        radii.shape != (n,)
        or n >= 2**31
        or radii.dtype != torch.int32
        or radii.device != stream.device
        or not radii.is_contiguous()
        or gradient is None
        or gradient.shape != (n, 4)
        or any(t.numel() != n for t in outputs)
        or any(
            t.dtype != torch.float32 or t.device != radii.device or not t.is_contiguous()
            for t in (gradient, *outputs)
        )
    ):
        raise ValueError(
            "IVP requires contiguous int32 radii [N], float32 gradients [N, 4] "
            "and four float32 buffers of length N on the current GPU."
        )
    error = _library(stream.device.index).ivp(
        n,
        radii.data_ptr(),
        gradient.data_ptr(),
        *(t.data_ptr() for t in outputs),
        stream.cuda_stream,
    )
    if error:
        raise RuntimeError(f"IVP kernel failed: {error.decode()}")


@torch.no_grad()
def fused_adam_step(optimizer):
    """Update the main Gaussian groups in place using their existing torch Adam state."""
    stream = torch.cuda.current_stream()
    pending = []
    initialize = False
    for group in optimizer.param_groups:
        if (
            len(group["params"]) != 1
            or group["betas"] != (0.9, 0.999)
            or any(
                group.get(k)
                for k in ("weight_decay", "amsgrad", "maximize", "capturable", "differentiable")
            )
        ):
            raise ValueError("Fused Adam expects the default FastGS main optimizer settings.")
        param = group["params"][0]
        if param.grad is None:
            continue
        if (
            param.device != stream.device
            or param.dtype != torch.float32
            or param.numel() >= 2**31
            or param.grad.layout != torch.strided
        ):
            raise ValueError("Fused Adam requires dense float32 tensors on the current GPU.")
        state = optimizer.state.get(param)
        if not state:
            initialize = True
            continue

        # The model can store a matrix with contiguous columns. Traverse the
        # same physical order in all buffers, copying only the gradient if needed.
        tensors = (param, param.grad, state["exp_avg"], state["exp_avg_sq"])
        if param.ndim == 2 and not param.is_contiguous() and param.t().is_contiguous():
            tensors = tuple(t.t() for t in tensors)
        if not tensors[1].is_contiguous():
            tensors = (tensors[0], tensors[1].contiguous(), *tensors[2:])
        if any(
            t.device != stream.device
            or t.dtype != torch.float32
            or t.shape != tensors[0].shape
            or not t.is_contiguous()
            for t in tensors
        ):
            raise ValueError("Incompatible Adam parameter, gradient or moment buffers.")
        pending.append((state, group, tensors))

    # Let PyTorch initialize new state, including after parameter replacement.
    if initialize:
        return optimizer.step()

    kernel = _library(stream.device.index).dense_adam
    for state, group, tensors in pending:
        state["step"] += 1
        step = float(state["step"])
        scale = -group["lr"] / (1 - 0.9**step)
        correction = (1 - 0.999**step) ** 0.5
        error = kernel(
            tensors[0].numel(),
            *(t.data_ptr() for t in tensors),
            scale,
            correction,
            group["eps"],
            stream.cuda_stream,
        )
        if error:
            raise RuntimeError(f"Dense Adam kernel failed: {error.decode()}")


if __name__ == "__main__":
    print("DARESplat CUDA kernels ready:", load_kernels()._name)
