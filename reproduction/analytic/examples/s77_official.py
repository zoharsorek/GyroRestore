"""Complete the released-field GDN comparison on the fixed E1 scoring regions."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from s68_controls import masks
from s77_e1 import C, load_png, operator, psnr, split_stream

from gyrorestore import gyrodeblur

RECORDS = Path(__file__).resolve().parents[2] / "records"


@torch.inference_mode()
def score(args):
    torch.set_num_threads(args.threads)
    boxes = json.loads((RECORDS / "s77-e1-prep/crops.json").read_text())["boxes"]
    cases = args.cases or sorted(map(int, boxes))
    if len(set(cases)) != len(cases) or any(str(case) not in boxes for case in cases):
        raise ValueError("unknown or duplicate case")
    stream = split_stream(args.root, "test")
    gdn = gyrodeblur.load_network(args.gdn, device=args.device)
    with args.output.open("x", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["frame", "score_pixels", "gdn_official_display", "gdn_official_linear"])
        for case in cases:
            stem = f"{case:06d}"
            top, left = box = boxes[str(case)]
            sharp = load_png(args.root / "test/sharp" / f"{stem}.png")
            x = sharp[:, top : top + C, left : left + C].contiguous()
            scope = masks(x, operator(case, box, stream).mask)["score"]
            obs = load_png(args.root / "test/avg_blur" / f"{stem}.png").to(args.device)
            field = np.load(args.root / "test/camera_motion_field" / f"{stem}.npy")
            field = torch.from_numpy(field.transpose(2, 0, 1).copy()).float().to(args.device)
            result = gyrodeblur.predict(gdn, obs, field)[:, top : top + C, left : left + C].cpu()
            writer.writerow(
                [
                    stem,
                    int(scope.sum()),
                    psnr(result, x, scope, True),
                    psnr(result, x, scope, False),
                ]
            )
            f.flush()


def statistics(path):
    from s_fair_eval import cluster_bootstrap

    with path.open() as f:
        rows = list(csv.DictReader(f))
    rows.sort(key=lambda r: int(r["frame"]))
    ids = [int(r["frame"]) for r in rows]
    if ids != list(range(1, 641)):
        raise ValueError(
            "Expected one released-field GDN measurement for every official test frame"
        )
    original = {}
    for file in sorted((RECORDS / "s77-e1/all").glob("rows_*.jsonl")):
        for line in file.read_text().splitlines():
            case = json.loads(line)
            if case["id"] in original:
                raise ValueError("Duplicate reference measurement")
            original[case["id"]] = case["std"]
    if set(ids) != original.keys():
        raise ValueError("Incomplete reference measurements")
    labels = json.loads((RECORDS / "s77-e1-prep/blocks.json").read_text())["blocks"]
    clusters = np.array([labels[str(i)] for i in ids])
    keys = np.unique(clusters)
    results = {}
    for short, unit in [("disp", "display"), ("lin", "linear")]:
        pred = np.array([float(row["gdn_official_" + unit]) for row in rows])
        baseline = np.array([original[i]["ours"][short] for i in ids])
        delta = baseline - pred
        if not np.isfinite(delta).all():
            raise ValueError("Nonfinite scores")
        overlap = [
            pred[j] - original[i]["gdn_official"][short]
            for j, i in enumerate(ids)
            if "gdn_official" in original[i]
        ]
        results[unit] = dict(
            frames=len(ids),
            solver_psnr=float(baseline.mean()),
            gdn_psnr=float(pred.mean()),
            mean_difference=float(delta.mean()),
            median_difference=float(np.median(delta)),
            ci=cluster_bootstrap(delta, clusters),
            wins=int((delta > 0).sum()),
            positive_blocks=sum(bool(delta[clusters == k].mean() > 0) for k in keys),
            blocks=len(keys),
            historical_overlap=len(overlap),
            mean_overlap_delta=float(np.mean(overlap)),
            max_abs_overlap_delta=float(np.max(np.abs(overlap))),
        )
    return results


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cmds = cli.add_subparsers(dest="cmd", required=True)
    stat = cmds.add_parser(
        "stats", help="summarize complete released-field scores against the frozen solver"
    )
    stat.add_argument("csv", type=Path)
    parser = cmds.add_parser(
        "score", help="run the official GDN checkpoint on released observations and fields"
    )
    parser.add_argument(
        "root", type=Path, help="GyroBlur-Synth directory containing test/ and gyro_test.txt"
    )
    parser.add_argument("output", type=Path, help="new CSV of released-field GDN crop scores")
    parser.add_argument("--gdn", type=Path, required=True)
    parser.add_argument("--device", default="mps", choices=["cpu", "cuda", "mps"])
    parser.add_argument(
        "--cases", type=int, nargs="+", help="optional explicit IDs for a parity check"
    )
    parser.add_argument("--threads", type=int, default=3)
    args = cli.parse_args()
    if args.cmd == "stats":
        print(json.dumps(statistics(args.csv), indent=2))
    else:
        score(args)


if __name__ == "__main__":
    main()
