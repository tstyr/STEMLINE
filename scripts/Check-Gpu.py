"""Run using .engine/Scripts/python.exe after installing the matching AMD runtime."""
import json
import torch

if not torch.cuda.is_available():
    raise SystemExit("GPU not available. Check the exact Windows, driver, and AMD PyTorch matrix.")
x = torch.randn(1024, 1024, device="cuda", dtype=torch.float16)
y = x @ x.T
assert torch.isfinite(y).all()
wave = torch.randn(16000, device="cuda")
spectrum = torch.stft(wave, n_fft=2048, hop_length=160, return_complex=True,
                      window=torch.hann_window(2048, device="cuda"))
assert torch.isfinite(spectrum).all()
torch.cuda.synchronize()
print(json.dumps({"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
                  "hip": torch.version.hip, "tensor_and_stft_test": "passed",
                  "transcription_test": "still required"}, ensure_ascii=False))
