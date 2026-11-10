#!/usr/bin/env python3
"""Fetch the public GyroBlur-Synth release into an untracked local data directory.

Enumerates each Drive folder through `embeddedfolderview`, which returns every entry
in one request rather than the 300-item slice the interactive folder page yields, then
downloads what is missing. Safe to interrupt and re-run: a file whose bytes already
parse is kept, so a resumed run only fetches the remainder.

Every downloaded file is validated before it is accepted — a PNG must open as a PNG and
an .npy must load as a finite float32 H/2 x W/2 x 16 field — so a Drive HTML error page
or a truncated transfer is never promoted into the dataset.

This script only acquires bytes. The manifest the rest of the project consumes is written
by the package's own tested writer, which owns the authoritative key names, so run that
afterwards rather than having this script emit a second manifest shape:

    uv run --frozen python examples/fetch_gyroblur.py --split test --root data
    uv run --frozen gyrorestore prepare-gyroblur --root data/GyroBlur-Synth/test \
        --output runs/test-manifest.json

    uv run --frozen python examples/fetch_gyroblur.py --split train --kinds sharp,avg_blur --limit 4
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

from gyrorestore.public_asset import fetch

ROOT_FOLDER = "1Bv-A2biucSXWS8EwwoLVzREDcwoDrjzi"
VIEW = "https://drive.google.com/embeddedfolderview?id={}#list"
FILE = "https://drive.google.com/uc?export=download&id={}"
AGENT = {"User-Agent": "Mozilla/5.0 (research dataset fetch)"}
ENTRY = re.compile(
    r'id="entry-([A-Za-z0-9_-]{25,45})".*?<div class="flip-entry-title">([^<]+)</div>',
    re.S,
)


def get(url, *, attempts=4):
    """Fetch bytes, retrying the transient statuses Drive uses when it throttles."""
    for attempt in range(attempts):
        try:
            with urlopen(Request(url, headers=AGENT), timeout=120) as response:
                return response.read()
        except (URLError, ConnectionError, TimeoutError) as error:
            # Same reasoning as fetch_one: a folder listing hits the same dropped
            # connections, which are ConnectionErrors rather than URLErrors.
            code = getattr(error, "code", None)
            fatal = code is not None and code not in {403, 429, 500, 502, 503, 504}
            if fatal or attempt == attempts - 1:
                raise
            time.sleep(2**attempt * 3)
    raise RuntimeError("unreachable")


def listing(folder_id):
    """Every (id, name) in a public folder, in the order Drive returns them."""
    html = get(VIEW.format(folder_id)).decode("utf-8", "replace")
    return [(m.group(1), m.group(2)) for m in ENTRY.finditer(html)]


def fetch_one(file_id, name, destination, *, attempts=4):
    """Delegate the download, validation and hashing to the package's tested fetcher.

    `public_asset.fetch` verifies a PNG opens as a PNG and an .npy is a finite float32
    H/2 x W/2 x 16 field before renaming the .part file into place, so a throttle page
    or a truncated transfer never lands in the dataset. Drive additionally throttles
    with 403/429, which that fetcher treats as fatal, so the retry for those lives here;
    a file already present and valid is returned untouched.
    """
    kind = "png" if name.endswith(".png") else "npy"
    existed = destination.exists()
    for attempt in range(attempts):
        try:
            record = fetch(FILE.format(file_id), destination, kind=kind)
            return ("kept" if existed else "fetched"), record["sha256"]
        except (URLError, ConnectionError, TimeoutError) as error:
            # Drive's dropped connections arrive as ConnectionResetError or http.client's
            # RemoteDisconnected, which are NOT URLErrors, so ConnectionError has to be in
            # the base. Not bare OSError, though: that also catches disk-full, permission
            # and path errors, which can never succeed on retry and would burn four backoff
            # rounds each before failing anyway. Branch on the code, since HTTPError (a
            # URLError) carries one and connection-level failures do not: a throttle is
            # worth retrying, a 404 is not, a dropped connection always is.
            code = getattr(error, "code", None)
            if (code is not None and code not in {403, 429}) or attempt == attempts - 1:
                raise
            time.sleep(2**attempt * 3)
        except ValueError:
            # Drop the rejected partial; otherwise every refused transfer leaves a
            # .part behind in the directory we later want to call exactly the release.
            destination.with_suffix(destination.suffix + ".part").unlink(missing_ok=True)
            # A file already on disk that no longer validates is discarded and refetched.
            if not existed or attempt == attempts - 1:
                raise
            destination.unlink(missing_ok=True)
            existed = False
    raise RuntimeError("unreachable")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["test", "train"], required=True)
    parser.add_argument(
        "--kinds",
        default="sharp,avg_blur,camera_motion_field,sat_mask",
        help="comma-separated subfolders; absent ones are skipped",
    )
    parser.add_argument("--root", default="data", help="untracked destination directory")
    parser.add_argument("--limit", type=int, help="stop after this many cases per kind")
    parser.add_argument("--ids", help="file of case ids (one per line): fetch only these (019 §77)")
    args = parser.parse_args()
    wanted = None
    if args.ids:
        wanted = {int(v) for v in Path(args.ids).read_text().split()}

    base = Path(args.root) / "GyroBlur-Synth"
    base.mkdir(parents=True, exist_ok=True)

    top = dict((name, fid) for fid, name in listing(ROOT_FOLDER))
    print("release root:", ", ".join(sorted(top)))

    for name, fid in top.items():
        if name.endswith(".txt"):
            target = base / name
            if not target.exists():
                target.write_bytes(get(FILE.format(fid)))
                print(f"  {name}: fetched")

    if args.split not in top:
        raise SystemExit(f"{args.split} not present in the release root")
    folders = dict((name, fid) for fid, name in listing(top[args.split]))
    print(f"{args.split}/ contains:", ", ".join(sorted(folders)))

    for name, fid in folders.items():
        if name.endswith(".txt"):
            target = base / args.split / name
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                target.write_bytes(get(FILE.format(fid)))
                print(f"  {name}: fetched")

    totals = {}
    for kind in args.kinds.split(","):
        if kind not in folders:
            print(f"{kind}: absent from {args.split}/ — skipped")
            continue
        entries = listing(folders[kind])
        if wanted is not None:
            entries = [(f, n) for f, n in entries if int(Path(n).stem) in wanted]
        if args.limit:
            entries = entries[: args.limit]
        destination = base / args.split / kind
        destination.mkdir(parents=True, exist_ok=True)
        kept = fetched = failed = 0
        print(f"{kind}: {len(entries)} entries")
        for index, (file_id, name) in enumerate(entries, 1):
            try:
                outcome, _ = fetch_one(file_id, name, destination / name)
                if outcome == "kept":
                    kept += 1
                else:
                    fetched += 1
            except Exception as error:  # keep going; a resumed run retries the gaps
                failed += 1
                print(f"  {name}: {error}", file=sys.stderr)
            if index % 25 == 0 or index == len(entries):
                print(
                    f"  {index}/{len(entries)}  fetched {fetched}  kept {kept}  failed {failed}",
                    flush=True,
                )
        totals[kind] = {"entries": len(entries), "fetched": fetched, "kept": kept, "failed": failed}

    print(json.dumps(totals, indent=2, allow_nan=False))
    if args.split == "test" and not any(t["failed"] for t in totals.values()):
        print(
            "\nnext: uv run --frozen gyrorestore prepare-gyroblur"
            f" --root {base / 'test'} --output runs/test-manifest.json"
        )


if __name__ == "__main__":
    main()
