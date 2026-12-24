"""Package distributable source, never user audio, keys, environments, or caches."""
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile
import tomllib

root = Path(__file__).resolve().parent.parent
version = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
output = root / "output" / f"stemline-{version}.zip"
output.parent.mkdir(exist_ok=True)
folders = ["server", "web", "evaluation", "scripts", "docs", "tests", "cloud", ".github"]
files = [root / p for p in ["README.md", "Start-STEMLINE.bat", "pyproject.toml", "uv.lock", ".python-version", ".gitignore", ".dockerignore"]]
for name in folders:
    for path in (root / name).rglob("*"):
        if not path.is_file() or "__pycache__" in path.parts or path.suffix in {".pyc", ".log"}:
            continue
        if name == "evaluation" and (path.parent != root/"evaluation" or path.name not in {
                "__init__.py", "compare.py", "pipeline.py", "multtipop.py", "rwc_band.py", "manifest.example.json", "pipeline.example.json"}):
            continue
        if path.is_symlink() or not path.resolve().is_relative_to(root):
            raise RuntimeError(f"External path is not packaged: {path.name}")
        files.append(path)
with ZipFile(output, "w", ZIP_DEFLATED) as archive:
    for path in sorted(files):
        archive.write(path, path.relative_to(root).as_posix())
print(output)
