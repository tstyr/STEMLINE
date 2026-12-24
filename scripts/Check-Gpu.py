"""Check the operations STEMLINE needs on an NVIDIA (CUDA) or AMD (ROCm) GPU.

Run with .engine/Scripts/python.exe.  PyTorch names both vendors' device "cuda".
"""
import json

import torch


def main():
    runtime = f"ROCm {torch.version.hip}" if torch.version.hip else f"CUDA {torch.version.cuda}" if torch.version.cuda else "CPU build"
    if not torch.cuda.is_available():
        raise SystemExit(f"GPU not available ({runtime}, torch {torch.__version__}). "
                         "Run Install-Engine.ps1 -Backend NVIDIA or -Backend AMD, and check the GPU driver.")
    try:
        x = torch.randn(1024, 1024, device="cuda", dtype=torch.float16)/32
        assert torch.isfinite(x @ x.T).all(), "float16 matrix product"
        wave = torch.randn(16000, device="cuda")
        window = torch.hann_window(2048, device="cuda")
        spectrum = torch.stft(wave, n_fft=2048, hop_length=160, return_complex=True, window=window)
        restored = torch.istft(spectrum, n_fft=2048, hop_length=160, window=window, length=wave.numel())
        assert torch.allclose(restored, wave, atol=1e-3), "STFT round trip"
        with torch.inference_mode():
            features = torch.nn.Conv2d(1, 8, 3, padding=1).cuda()(spectrum.abs()[None, None])
            output, _ = torch.nn.GRU(features.shape[1]*features.shape[2], 32, bidirectional=True, batch_first=True).cuda()(
                features.flatten(1, 2).transpose(1, 2))
        assert torch.isfinite(output).all(), "convolution and recurrent layers"
        torch.cuda.synchronize()
    except (RuntimeError, AssertionError) as error:
        # Typical: this PyTorch build has no kernels for the card's generation.
        raise SystemExit(f"GPU test failed on {torch.cuda.get_device_name(0)} ({runtime}, built for "
                         f"{' '.join(torch.cuda.get_arch_list())}): {error}") from None
    properties = torch.cuda.get_device_properties(0)
    print(json.dumps({"gpu": torch.cuda.get_device_name(0), "runtime": runtime, "torch": torch.__version__,
                      "vram_gb": round(properties.total_memory/2**30, 1), "operations_test": "passed",
                      "transcription_test": "still required"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
