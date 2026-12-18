import time, torch
print("torch", torch.__version__)
print("xpu available:", torch.xpu.is_available())
if torch.xpu.is_available():
    p = torch.xpu.get_device_properties(0)
    print("device:", p.name, "| mem GB:", round(p.total_memory / 2**30, 1))
    a = torch.randn(4096, 4096, device="xpu", dtype=torch.bfloat16)
    torch.xpu.synchronize(); t = time.time()
    for _ in range(20): b = a @ a
    torch.xpu.synchronize()
    print("bf16 matmul TFLOPS ~", round(20 * 2 * 4096**3 / (time.time() - t) / 1e12, 1))
import torchaudio; print("torchaudio", torchaudio.__version__)
import qwen_tts; print("qwen_tts import OK")
