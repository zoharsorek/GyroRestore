"""Distribution contents are part of the reproducibility contract."""

import hashlib
import json
import re
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path


def test_built_distributions_include_protocol_and_complete_tests(tmp_path):
    root = Path(__file__).resolve().parents[1]
    # Preserve original CRLF bytes when Git checks out the vendored authors' files.
    assert "src/gyrorestore/_vendor/** -text" in (root / ".gitattributes").read_text()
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
        assert "gyrorestore/_vendor/gyrodeblurnet/ORIGIN.json" in names
        ircnn = "gyrorestore/_vendor/ircnn/"
        for name, digest in json.loads(archive.read(ircnn + "ORIGIN.json"))["files"].items():
            assert hashlib.sha256(archive.read(ircnn + name)).hexdigest() == digest
        assert "gyrorestore/_vendor/gyrodeblurnet/model.py" in names
        vendor = "gyrorestore/_vendor/gyrodeblurnet/"
        origin = json.loads(archive.read(vendor + "ORIGIN.json"))
        for name, digest in {**origin["files"], **origin["binary_files"]}.items():
            assert hashlib.sha256(archive.read(vendor + name)).hexdigest() == digest
        assert any(name.endswith("/THIRD_PARTY_NOTICES/GyroDeblurNet.txt") for name in names)
        assert any(name.endswith("/licenses/LICENSE") for name in names)
        assert any(name.endswith("/THIRD_PARTY_NOTICES/DPIR.txt") for name in names)
        assert not any("version_0" in name or "background" in name for name in names)
    with tarfile.open(next(tmp_path.glob("*.tar.gz"))) as archive:
        names = {"/".join(name.split("/")[1:]) for name in archive.getnames()}
        assert {
            "tests/conftest.py",
            "protocols/001-foundation.md",
            "docs/design.md",
            "MIDWAY_SUMMARY.md",
            "CITATION.cff",
            "examples/README.md",
            "docs/README.md",
            "docs/getting-started.md",
            "docs/results.md",
            "reports/README.md",
            "protocols/005-gyrodeblurnet-integration.md",
        } <= names
        assert {"tests/fixtures/dpir-reference.json", "protocols/003-published-prior.md"} <= names
        assert {
            "configs/data-registry.json",
            "configs/external-assets.json",
            "manifests/120113.json",
        } <= names


def test_each_production_module_has_a_dedicated_test_and_justification():
    root = Path(__file__).resolve().parents[1]
    code_map = (root / "docs/code-map.md").read_text()
    for module in (root / "src/gyrorestore").glob("*.py"):
        if module.name == "__init__.py":
            continue
        assert (root / "tests" / f"test_{module.stem}.py").is_file()
        assert f"`{module.name}`" in code_map


def test_navigation_links_resolve_in_source_distribution():
    """The entry points must work in a clone and in the packaged research source."""
    root = Path(__file__).resolve().parents[1]
    pages = [
        "README.md",
        "CONTRIBUTING.md",
        "docs/README.md",
        "docs/getting-started.md",
        "docs/results.md",
        "docs/roadmap.md",
        "examples/README.md",
        "protocols/README.md",
        "reports/README.md",
    ]
    for name in pages:
        page = root / name
        for target in re.findall(r"\[[^\]]*\]\(([^)]+)\)", page.read_text()):
            if "://" not in target and not target.startswith("#"):
                assert (page.parent / target.split("#")[0]).is_file(), (name, target)


def test_data_registry_and_external_asset_claims():
    root = Path(__file__).resolve().parents[1]
    registry = json.loads((root / "configs/data-registry.json").read_text())
    assert len(registry["recordings"]) == 6
    assert sorted(r["exposure_ms_from_notes"] for r in registry["recordings"]) == [
        2,
        8,
        16,
        30,
        90,
        190,
    ]
    present = registry["recordings"][0]
    manifest = root / present["manifest"]
    assert hashlib.sha256(manifest.read_bytes()).hexdigest() == present["manifest_sha256"]
    records = json.loads(manifest.read_text())["frames"]
    assert len(records) == 681 and not any(r["eligible"] for r in records)
    partial = next(r for r in registry["recordings"] if r["capture_suffix"] == "123513")
    snapshot = root / partial["intake_report"]
    assert hashlib.sha256(snapshot.read_bytes()).hexdigest() == partial["intake_report_sha256"]
    observed = json.loads(snapshot.read_text())
    assert observed["available_tiffs"] == len(observed["images"])
    assert observed["unavailable_expected_tiffs"] == (
        observed["camera"]["unique_frame_ids"]
        - observed["available_tiffs"]
        + len(observed["orphan_tiff_ids"])
    )
    assets = json.loads((root / "configs/external-assets.json").read_text())["assets"]
    assert {a["name"] for a in assets} == {
        "NAFNet",
        "GyroDeblurNet",
        "GyroDVD",
        "AdaRevD",
        "EVSSM",
        "DPIR",
        "IRCNN",
    }
    for asset in assets:
        assert len(asset["source_revision"]) == 40
        assert not asset["eligible_for_claim"] and asset["reproduction_status"] == "not_run"


def test_writeup_source_anchors_still_point_at_what_they_claim():
    """The writeup's structural claims cite file and line; line numbers drift.

    The numbers-to-artifacts table in that README needs no test: a figure copied from a
    report matches the report by provenance. This table is the other half -- prose and
    equations describing code -- which is where every error in the first review pass was,
    and which matches only if someone opens the source. Unenforced it degrades into the
    worst state, pointing confidently at the wrong line, so following it is worse than
    having no table.
    """
    root = Path(__file__).resolve().parents[1]
    readme = (root / "writeup/README.md").read_text()
    rows = re.findall(
        r"^\|[^|]+\|\s*`([^`]+\.py):(\d+)`\s*\|\s*`([^`]+)`\s*\|$", readme, re.MULTILINE
    )
    # A malformed pattern matches nothing and an empty loop passes, which is the silent
    # clean-negative this project has already been bitten by twice.
    assert len(rows) >= 10, f"expected the anchor table to parse; got {len(rows)} rows"
    for path, number, token in rows:
        lines = (root / path).read_text().splitlines()
        index = int(number)
        assert 1 <= index <= len(lines), f"{path}:{index} is past end of file"
        # Subsumed by the uniqueness assertion below -- kept because its message names
        # what the line says now, which is the more useful error for a plain drift.
        assert token in lines[index - 1], (
            f"{path}:{index} no longer contains {token!r} -- it is now "
            f"{lines[index - 1].strip()!r}; fix the anchor or the claim"
        )
        # The token must identify ONE line, or a drifted anchor can slide onto a
        # coincidentally matching neighbour and pass while pointing at the wrong code --
        # which is the failure the table exists to prevent, surviving its own guard.
        matches = [n for n, line in enumerate(lines, 1) if token in line]
        assert matches == [index], (
            f"{token!r} appears at lines {matches} of {path}, so it cannot pin {index}; "
            "choose a token unique to the line the claim is about"
        )


def test_writeup_artifact_citations_are_tracked():
    """Every artifact the writeup cites must exist in a clone, not just on one machine.

    The source-anchor table has a test; the numbers-to-artifacts table did not, and a row
    citing `runs/sigma.json` survived there because `runs/` is gitignored. That is the same
    failure as citing a gitignored planning document: a pointer that resolves for the
    author and for nobody else, on the row whose measurement is upstream of most of the
    document's numbers.

    EXEMPT BY DESIGN: published denoiser weights. They are deliberately external -- see
    the skips in test_ircnn.py and test_gyrodeblur.py -- and are fetched rather than
    committed. If this test ever fails on a `.pth` path, the fix is to name the
    checkpoint in prose instead of citing it as a path. It is NOT to commit the binary,
    which would resolve the guard by breaking the convention the guard exists inside.
    """
    root = Path(__file__).resolve().parents[1]
    text = (root / "writeup/README.md").read_text() + (root / "writeup/status.tex").read_text()
    suffixes = "json|jsonl|md|csv|npz|npy|pth|txt|yml|yaml|toml"
    pattern = rf"(?:`|texttt\{{)([a-z][\w/.\\-]+\.(?:{suffixes}))(?:`|\}})"
    cited = {match.replace("\\_", "_") for match in re.findall(pattern, text)}
    # Four rather than six: the guard exists to catch a regex break, which gives zero.
    # A threshold one row below the current count would trip on legitimately dropping
    # two citations, which is a false alarm the guard was never meant to raise.
    assert len(cited) >= 4, f"expected the citation tables to parse; got {sorted(cited)}"
    for path in sorted(cited):
        listed = subprocess.run(
            ("git", "ls-files", "--error-unmatch", path), cwd=root, capture_output=True
        )
        assert listed.returncode == 0, (
            f"{path} is cited by the writeup but is not tracked in git, so it does not "
            "exist in a clone; cite a committed artifact instead"
        )
