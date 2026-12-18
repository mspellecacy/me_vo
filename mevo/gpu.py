"""Device selection. Probes XPU in a subprocess because a broken Intel runtime aborts the process."""
import functools
import subprocess
import sys

_PROBE = "import torch; x = torch.ones(8, device='xpu'); print(float((x @ x).item()))"


@functools.cache
def xpu_works() -> bool:
    try:
        r = subprocess.run([sys.executable, "-c", _PROBE], capture_output=True, text=True, timeout=180)
    except subprocess.TimeoutExpired:
        return False
    return r.returncode == 0 and r.stdout.strip().startswith("8")


def pick_device(pref: str = "auto") -> str:
    if pref != "auto":
        return pref
    import torch

    if torch.cuda.is_available():
        return "cuda:0"
    if torch.xpu.is_available():
        if xpu_works():
            return "xpu:0"
        print("[gpu] XPU present but the Intel compute runtime crashed; falling back to CPU. See README 'GPU driver'.",
              file=sys.stderr)
    return "cpu"


def pick_dtype(device: str):
    import torch

    return torch.float32 if device == "cpu" else torch.bfloat16
