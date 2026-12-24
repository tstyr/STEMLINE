"""Choose the PyTorch build that matches this PC's GPU. Standard library only.

Used by Install-Engine.ps1.  Prints a JSON plan; it never installs anything itself.
NVIDIA and AMD builds share one PyTorch version so both vendors run the same code.
"""
import argparse
import json
import re
import subprocess
import sys

TORCH = "2.11.0"
ROCM = "7.14.1"
NVIDIA_INDEX = "https://download.pytorch.org/whl/"
CPU_INDEX = NVIDIA_INDEX + "cpu"
AMD_INDEX = "https://repo.amd.com/rocm/whl-multi-arch"

# Radeon products listed for Windows in AMD's ROCm 7.14.1 compatibility matrix.
# https://rocm.docs.amd.com/en/docs-7.14.1/compatibility/compatibility-matrix.html
# An unlisted card is reported as such instead of being guessed from its number.
AMD_TARGETS = {
    "gfx1030": ("PRO V620", "PRO W6800"),
    "gfx1100": ("RX 7900 XTX", "RX 7900 XT", "RX 7900 GRE", "PRO W7900 DUAL SLOT", "PRO W7900",
                "PRO W7800 48GB", "PRO W7800"),
    "gfx1101": ("RX 7800 XT", "RX 7700 XT", "RX 7700", "PRO W7700", "PRO V710"),
    "gfx1102": ("RX 7600",),
    "gfx1200": ("RX 9060 XT LP", "RX 9060 XT", "RX 9060"),
    "gfx1201": ("RX 9070 XT", "RX 9070 GRE", "RX 9070", "AI PRO R9700S", "AI PRO R9700", "AI PRO R9600D"),
}


def amd_target(name):
    """Return the ROCm chip name for a listed Radeon, or None."""
    product = re.sub(r"\((?:TM|R)\)|[™®]", " ", name, flags=re.I).upper()
    product = " ".join(product.split())
    if "RADEON" not in product:
        return None
    model = product.split("RADEON", 1)[1].strip()
    model = re.sub(r"\s+(?:GRAPHICS|SERIES)$", "", model)
    for target, products in AMD_TARGETS.items():
        if model in products:
            return target
    return None


def cpu_plan(reason):
    return {"backend": "CPU", "device": "CPU", "index": CPU_INDEX, "reason": reason,
            # Without the tag, an installed GPU build of the same version would be kept.
            "packages": [f"torch=={TORCH}+cpu", f"torchaudio=={TORCH}+cpu"]}


def nvidia_plan(name, capability):
    # CUDA 12.8 builds dropped Maxwell/Pascal/Volta; CUDA 12.6 builds lack Blackwell.
    if capability < 5:
        return None
    build = "cu126" if capability < 7.5 else "cu128"
    return {"backend": "NVIDIA", "device": name, "index": NVIDIA_INDEX+build,
            "packages": [f"torch=={TORCH}+{build}", f"torchaudio=={TORCH}+{build}"],
            "reason": f"NVIDIA compute capability {capability}"}


def amd_plan(name, target):
    return {"backend": "AMD", "device": name, "index": AMD_INDEX,
            "packages": [f"torch[device-{target}]=={TORCH}+rocm{ROCM}", f"torchaudio=={TORCH}+rocm{ROCM}"],
            "reason": f"ROCm {ROCM} / {target}"}


def choose(requested, nvidia, adapters):
    """nvidia: [(name, capability)], adapters: Windows display adapter names."""
    requested = requested.upper()
    if requested == "CPU":
        return cpu_plan("CPUを指定しました")
    plans = {"NVIDIA": [p for p in (nvidia_plan(*gpu) for gpu in nvidia) if p],
             "AMD": [amd_plan(name, amd_target(name)) for name in adapters if amd_target(name)]}
    if requested in plans:
        if plans[requested]:
            return plans[requested][0]
        seen = ", ".join(dict.fromkeys([n for n, _ in nvidia]+list(adapters))) or "なし"
        raise ValueError(f"対応する{requested} GPUを確認できません（検出: {seen}）。対応表とドライバーを確認するか、-Backend CPU を指定してください")
    available = plans["NVIDIA"] + plans["AMD"]
    if available:
        return available[0]
    return cpu_plan("自動導入に対応するGPUを確認できないため、CPU版を使います（検出: "+(", ".join(adapters) or "なし")+"）")


def run(command):
    try:
        done = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return done.stdout if done.returncode == 0 else ""


def installed():
    """Whether the PyTorch already present in this environment can use a GPU."""
    try:
        import torch
    except (ImportError, OSError):
        return False
    return torch.cuda.is_available()


def detect():
    nvidia = []
    for line in run(["nvidia-smi", "--query-gpu=name,compute_cap", "--format=csv,noheader"]).splitlines():
        name, _, capability = line.rpartition(",")
        try:
            nvidia.append((name.strip(), float(capability)))
        except ValueError:
            continue
    adapters = []
    if sys.platform == "win32":
        script = ("[Console]::OutputEncoding=[Text.Encoding]::UTF8; "
                  "Get-CimInstance Win32_VideoController | ForEach-Object { $_.Name }")
        adapters = [line.strip() for line in run(["powershell", "-NoProfile", "-Command", script]).splitlines() if line.strip()]
    return nvidia, adapters


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["Auto", "NVIDIA", "AMD", "CPU"], default="Auto")
    parser.add_argument("--installed", action="store_true", help="only report whether the installed PyTorch sees a GPU")
    args = parser.parse_args()
    if args.installed:
        print(installed())
        raise SystemExit
    try:
        print(json.dumps(choose(args.backend, *detect()), ensure_ascii=True))
    except ValueError as error:
        raise SystemExit(str(error)) from None
