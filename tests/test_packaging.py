import subprocess
import sys
import zipfile
from pathlib import Path


def test_source_package_includes_pipeline_without_private_evaluation_data(tmp_path):
    root = Path(__file__).resolve().parents[1]
    (tmp_path/'scripts').mkdir()
    (tmp_path/'scripts/package.py').write_bytes((root/'scripts/package.py').read_bytes())
    (tmp_path/'Start-STEMLINE.bat').write_bytes((root/'Start-STEMLINE.bat').read_bytes())
    for name in ['README.md','uv.lock','.python-version','.gitignore','.dockerignore']:
        (tmp_path/name).write_text('fixture', encoding='utf-8')
    (tmp_path/'pyproject.toml').write_text('[project]\nversion="0.0.1"\n', encoding='utf-8')
    evaluation = tmp_path/'evaluation'
    (evaluation/'private').mkdir(parents=True)
    for name in ['__init__.py','compare.py','pipeline.py','multtipop.py','rwc_band.py','manifest.example.json','pipeline.example.json']:
        (evaluation/name).write_text('public fixture', encoding='utf-8')
    for path in [evaluation/'manifest.json', evaluation/'reference.mid', evaluation/'private/pipeline.py']:
        path.write_text('private fixture', encoding='utf-8')
    completed = subprocess.run([sys.executable, str(tmp_path/'scripts/package.py')], capture_output=True, check=True)
    with zipfile.ZipFile(tmp_path/'output/stemline-0.0.1.zip') as archive:
        names = set(archive.namelist())
    assert {'Start-STEMLINE.bat','evaluation/pipeline.py','evaluation/multtipop.py','evaluation/rwc_band.py','evaluation/pipeline.example.json'} <= names
    assert not {'evaluation/manifest.json','evaluation/reference.mid','evaluation/private/pipeline.py'} & names
