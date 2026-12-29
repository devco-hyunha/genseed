"""Device selection and backend-safe helpers for CPU, CUDA, and DirectML."""
from contextlib import nullcontext

import torch
from torch.nn import functional as F


def is_dml(device) -> bool:
    if device is None:
        return False
    if isinstance(device, str):
        return device.lower() in {"dml", "directml"} or device.lower().startswith("privateuseone")
    return getattr(device, "type", "") == "privateuseone"


def is_cuda(device) -> bool:
    if device is None:
        return False
    if isinstance(device, str):
        return device.lower().startswith("cuda")
    return getattr(device, "type", "") == "cuda"


def device_label(device) -> str:
    if is_dml(device):
        return "dml"
    return str(torch.device(device))


def _directml_device():
    try:
        import torch_directml  # type: ignore[import-not-found]
    except ImportError as error:
        raise RuntimeError(
            "DirectML requires torch-directml (install with: pip install torch-directml)"
        ) from error
    return torch_directml.device()


def resolve_device(spec="auto") -> torch.device:
    if isinstance(spec, torch.device):
        return spec
    if spec is None:
        spec = "auto"
    name = str(spec).strip().lower()
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        try:
            return _directml_device()
        except RuntimeError:
            return torch.device("cpu")
    if name in {"dml", "directml"}:
        return _directml_device()
    if name.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA device requested, but torch.cuda.is_available() is False")
        return torch.device(name)
    if name == "cpu":
        return torch.device("cpu")
    return torch.device(spec)


def configure_backend(device):
    """Apply safe hardware-specific math optimizations for the target device."""
    if is_cuda(device):
        torch.backends.cuda.matmul.allow_tf32 = True
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.allow_tf32 = True


def cuda_has_native_bf16(device) -> bool:
    if not is_cuda(device) or not torch.cuda.is_available():
        return False
    try:
        major, _ = torch.cuda.get_device_capability(device)
        return major >= 8 and torch.cuda.is_bf16_supported()
    except Exception:
        return False


def resolve_amp_dtype(amp="none", device="cpu"):
    if amp is None:
        return None
    mode = str(amp).strip().lower()
    if mode in {"", "none", "fp32", "float32"}:
        return None
    if mode == "auto":
        if is_cuda(device):
            return torch.bfloat16 if cuda_has_native_bf16(device) else torch.float16
        return None
    if mode in {"bf16", "bfloat16"}:
        if is_dml(device):
            return None
        return torch.bfloat16
    if mode in {"fp16", "float16"}:
        if is_cuda(device):
            return torch.float16
        return None
    raise ValueError(f"unsupported AMP mode: {amp!r}")


def make_grad_scaler(device, amp_dtype):
    """Create a CUDA GradScaler only when running fp16 mixed precision on CUDA."""
    if is_cuda(device) and amp_dtype == torch.float16:
        return torch.amp.GradScaler("cuda")
    return None


def autocast_context(device, amp_dtype):
    if amp_dtype is None or is_dml(device):
        return nullcontext()
    device_type = torch.device(device).type
    if device_type not in {"cuda", "cpu"}:
        return nullcontext()
    return torch.amp.autocast(device_type=device_type, dtype=amp_dtype)


def clip_grad_norm(parameters, max_norm=1.0, device=None, error_if_nonfinite=True):
    if is_dml(device):
        return torch.nn.utils.clip_grad_norm_(
            parameters, max_norm, error_if_nonfinite=error_if_nonfinite, foreach=False
        )
    return torch.nn.utils.clip_grad_norm_(
        parameters, max_norm, error_if_nonfinite=error_if_nonfinite
    )


def safe_sdpa(q, k, v, *, is_causal=True, enable_gqa=False):
    if not enable_gqa or q.size(1) == k.size(1):
        return F.scaled_dot_product_attention(q, k, v, is_causal=is_causal)
    groups = q.size(1) // k.size(1)
    if is_dml(q.device):
        return F.scaled_dot_product_attention(
            q, k.repeat_interleave(groups, dim=1),
            v.repeat_interleave(groups, dim=1), is_causal=is_causal,
        )
    try:
        return F.scaled_dot_product_attention(q, k, v, is_causal=is_causal, enable_gqa=True)
    except (TypeError, RuntimeError):
        return F.scaled_dot_product_attention(
            q, k.repeat_interleave(groups, dim=1),
            v.repeat_interleave(groups, dim=1), is_causal=is_causal,
        )


def synchronize(device):
    if is_cuda(device):
        torch.cuda.synchronize(device)


def default_batch_workers(device, requested=4):
    if is_cuda(device) or is_dml(device):
        return 1
    return max(1, int(requested))
