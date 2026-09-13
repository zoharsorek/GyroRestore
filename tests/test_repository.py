"""Distribution contents are part of the reproducibility contract."""

import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path


def test_built_distributions_include_protocol_and_complete_tests(tmp_path):
    root = Path(__file__).resolve().parents[1]
    subprocess.run(
        [sys.executable, "-m", "build", "--no-isolation", "--outdir", str(tmp_path)],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    )
    with zipfile.ZipFile(next(tmp_path.glob("*.whl"))) as archive:
        names = archive.namelist()
        assert "gyrorestore/protocol.md" in names
        assert any(name.endswith("/licenses/LICENSE") for name in names)
        assert not any("version_0" in name or "background" in name for name in names)
    with tarfile.open(next(tmp_path.glob("*.tar.gz"))) as archive:
        names = {"/".join(name.split("/")[1:]) for name in archive.getnames()}
        assert {"tests/conftest.py", "protocols/001-foundation.md", "docs/design.md"} <= names


def test_each_production_module_has_a_dedicated_test_and_justification():
    root = Path(__file__).resolve().parents[1]
    code_map = (root / "docs/code-map.md").read_text()
    for module in (root / "src/gyrorestore").glob("*.py"):
        if module.name == "__init__.py":
            continue
        assert (root / "tests" / f"test_{module.stem}.py").is_file()
        assert f"`{module.name}`" in code_map
