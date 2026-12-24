"""Optional instrument-specific weights: pinned source, SHA-256 and licence for each file.

STEMLINE does not redistribute them.  `python -m server.band_models --install` downloads
them from the authors' own locations after showing the licences.
"""
import argparse
import hashlib
import os
import urllib.request
from pathlib import Path

HFMT = "https://huggingface.co/xavriley/midi-transcription-models/resolve/b7bec65a2b860aca72856b0feef58b5df407b777/"
ADTOF = "https://raw.githubusercontent.com/MZehren/ADTOF/b3968fb332f69b65ee07c089fc62f436503755db/adtof/models/"
MODELS = {
    "drums": dict(file="adtof-frame-rnn.data", size=5419973, licence="CC BY-NC-SA 4.0（非営利・継承）",
                  url=ADTOF+"Frame_RNN_adtofAll_0.data-00000-of-00001", credit="ADTOF / Zehren et al.",
                  sha256="ff611129cb4a4d30722a54251e893341a58a016a40c419ab1e3786fc77a04779"),
    "bass": dict(file="hfmt-filobass.pth", size=98882013, licence="MIT", url=HFMT+"filobass_20000_iterations.pth",
                 credit="hf_midi_transcription / Riley & Dixon",
                 sha256="cbc792a1b6b6002a73ee0a433c0fe5e097ee728034fe2ea70b24bd06b5026e84"),
}


def folder():
    data = Path(os.environ.get("STEMLINE_DATA", Path(__file__).resolve().parents[1]/".data"))
    return data/"models"/"band"


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            value.update(block)
    return value.hexdigest()


def installed():
    """Models whose file is present with the published size (cheap; used by diagnostics)."""
    found = {}
    for name, model in MODELS.items():
        path = folder()/model["file"]
        if path.is_file() and path.stat().st_size == model["size"]:
            found[name] = path
    return found


def verified(name):
    """Path of a model after a full hash check, or an error the user can act on."""
    path = installed().get(name)
    if path is None or digest(path) != MODELS[name]["sha256"]:
        raise RuntimeError(f"楽器専門モデル {name} が壊れているか未導入です。scripts/Install-Engine.ps1 -WithBandModels を再実行してください")
    return path


def install(names=None, report=print):
    target = folder()
    target.mkdir(parents=True, exist_ok=True)
    for name in names or MODELS:
        model = MODELS[name]
        path = target/model["file"]
        if path.is_file() and digest(path) == model["sha256"]:
            report(f"{name}: 導入済み")
            continue
        report(f"{name}: {model['credit']} / {model['licence']} / {model['size']/1e6:.0f} MB\n  {model['url']}")
        temporary = path.with_suffix(".part")
        try:
            request = urllib.request.Request(model["url"], headers={"User-Agent": "STEMLINE"})
            with urllib.request.urlopen(request, timeout=30) as source, temporary.open("wb") as output:
                while block := source.read(1 << 20):
                    output.write(block)
                    if output.tell() > model["size"]:
                        break
            if digest(temporary) != model["sha256"]:
                raise RuntimeError(f"{name} のハッシュが公開値と一致しません。ファイルは使用しません")
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
        report(f"{name}: SHA-256を確認して保存しました")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--install", action="store_true")
    if parser.parse_args().install:
        install()
    else:
        for key, value in MODELS.items():
            print(key, "導入済み" if key in installed() else "未導入", value["licence"], value["credit"])
