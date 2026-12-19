# Chỉ dùng để kiểm thử trên máy không có GPU: thay các lệnh CUDA stream của
# DataLoaderX bằng bản rỗng và chuyển tensor về CPU.
import contextlib, torch
if not torch.cuda.is_available():
    class _S:
        def __init__(self, *a, **k): pass
        def wait_stream(self, *a, **k): pass
    torch.cuda.Stream = _S
    torch.cuda.stream = lambda *a, **k: contextlib.nullcontext()
    torch.cuda.current_stream = lambda *a, **k: _S()
    torch.cuda.empty_cache = lambda: None
    _to = torch.Tensor.to
    def _to_cpu(self, *a, **k):
        if isinstance(k.get("device"), int): k["device"] = "cpu"
        return _to(self, *a, **k)
    torch.Tensor.to = _to_cpu
    torch.cuda.set_device = lambda *a, **k: None
