#!/usr/bin/env python3
"""019 §77u: labelled visual comparison page (user, 19 Nov: ringing and ghosting by eye), input 0
(GDN full recipe, exact H). One row per crop; click any image to toggle 2× (pixelated) zoom.

    python examples/s77u_page.py --run DIR   (DIR/images/<case>/*.png → DIR/images/index.html)
"""

import argparse
import html
import json
from pathlib import Path

COLUMNS = (
    ("sharp", "sharp (truth)"),
    ("y", "y: GDN recipe"),
    ("C8", "CG + pretrained DRUNet (paper)"),
    ("PNPRL_ots", "RL + pretrained DRUNet (swap)"),
    ("K0", "CG + our DRUNet (§77p, ours)"),
    ("PNPRL", "RL + our DRUNet"),
    ("K10", "ours → 10 RL post"),
)


def build(run, columns=COLUMNS, title="§77u: CG vs Richardson–Lucy data step", note=""):
    """run/images/<case>/*.png + run/rows.jsonl (§77u rows nest input 0 under "0") → index.html."""
    lines = (run / "rows.jsonl").read_text().splitlines()
    rows = {str(r["case"]): r for r in map(json.loads, lines)}
    dirs = [p.name for p in (run / "images").iterdir() if p.is_dir()]
    cases = sorted(dirs, key=lambda n: (int(n) if n.isdigit() else 0, n))  # "002" stays "002"
    head = "".join(f"<th>{html.escape(t)}</th>" for _, t in columns)
    body = []
    for c in cases:
        r = rows.get(c, {})
        r = r.get("0", r)
        cells = []
        for key, _ in columns:
            psnr = f"{r[key]['disp']:.2f} dB" if isinstance(r.get(key), dict) else ""
            img = f'<img src="{c}/{key}.png" loading="lazy">'
            cells.append(f"<td>{img}<br><small>{psnr}</small></td>")
        sigma = f"σ {r['sigma']:.4f}" if "sigma" in r else ""
        body.append(f"<tr><th>{c}<br><small>{sigma}</small></th>{''.join(cells)}</tr>")
    page = f"""<!doctype html><meta charset="utf-8"><title>{html.escape(title)}</title>
<style>
body{{font:13px system-ui;margin:16px;background:#f6f6f4;color:#222}}
table{{border-collapse:collapse}} td,th{{padding:4px;vertical-align:top;text-align:center}}
thead th{{position:sticky;top:0;background:#f6f6f4}}
img{{width:384px;image-rendering:pixelated;cursor:zoom-in}} img.z{{width:768px;cursor:zoom-out}}
</style>
<h2>{html.escape(title)}: GDN full recipe, exact gyro (labelled)</h2>
<p><b>{html.escape(note)}</b></p>
<p>Display-encoded (gamma 2.2), lossless PNG. Click an image for 2×. PSNR: display, central
scope.</p>
<table><thead><tr><th>case</th>{head}</tr></thead><tbody>{"".join(body)}</tbody></table>
<script>document.querySelectorAll('img').forEach(i=>i.onclick=()=>i.classList.toggle('z'))</script>
"""
    (run / "images" / "index.html").write_text(page)
    print("PAGE", run / "images" / "index.html", len(cases))


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--run", required=True)
    build(Path(a.parse_args().run))


if __name__ == "__main__":
    main()
