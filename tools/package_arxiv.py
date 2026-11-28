"""Build and verify a source-only arXiv archive for the consolidated paper."""

import argparse
import gzip
import os
import re
import shlex
import shutil
import subprocess
import tarfile
import tempfile
import time
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1] / "paper"
ENTRY = "arxiv.tex"


def build(source, output, epoch):
    output.mkdir()
    rules = output / "dependencies.mk"
    subprocess.run(
        [
            "tectonic",
            "--keep-intermediates",
            "--keep-logs",
            "--makefile-rules",
            rules,
            "--outdir",
            output,
            ENTRY,
        ],
        cwd=source,
        env={**os.environ, "SOURCE_DATE_EPOCH": epoch},
        check=True,
    )
    log = (output / "arxiv.log").read_text()
    if re.search(r"(?:Citation|Reference).*undefined|undefined (?:references|citations)", log):
        raise ValueError("Unresolved references in the final TeX pass")
    return rules


def sources(rules):
    # Tectonic expresses local inputs relative to its output directory.
    right = rules.read_text().split(" : ", 1)[1].replace("\\\n", " ")
    files = {}
    for name in shlex.split(right):
        path = Path(name)
        relative = path.relative_to(rules.parent) if path.is_absolute() else path
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Input outside the paper: {relative}")
        source = PAPER / relative
        if relative.suffix == ".tex" and relative.name != ENTRY:
            if "\\documentclass" in source.read_text():
                raise ValueError(f"Second manuscript entry point: {relative}")
        files[relative] = source
    files[Path("arxiv.bbl")] = rules.parent / "arxiv.bbl"
    return files


def package(destination):
    destination = destination.resolve()
    epoch = os.environ.get("SOURCE_DATE_EPOCH", str(int(time.time())))
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp).resolve()
        original = work / "original"
        files = sources(build(PAPER, original, epoch))
        archive = work / "source.tar.gz"
        with gzip.GzipFile(archive, "wb", mtime=0) as gz:
            with tarfile.open(fileobj=gz, mode="w", format=tarfile.USTAR_FORMAT) as tar:
                for relative, source in sorted(files.items()):
                    member = tarfile.TarInfo(relative.as_posix())
                    member.size = source.stat().st_size
                    with source.open("rb") as stream:
                        tar.addfile(member, stream)
        extracted = work / "extracted"
        with tarfile.open(archive, "r:gz") as tar:
            tar.extractall(extracted, filter="data")
        rebuilt = work / "rebuilt"
        build(extracted, rebuilt, epoch)
        if (original / "arxiv.pdf").read_bytes() != (rebuilt / "arxiv.pdf").read_bytes():
            raise ValueError("The extracted source produced a different PDF")
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=destination.parent) as stage:
            pending = Path(stage) / "source.tar.gz"
            shutil.copyfile(archive, pending)
            pending.replace(destination)
    print(f"Verified {len(files)} source files in {destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    package(parser.parse_args().archive)
