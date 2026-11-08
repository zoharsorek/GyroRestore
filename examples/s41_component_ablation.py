#!/usr/bin/env python3
"""§41 adaptive attribution of the §40 multi-corruption result."""

import argparse
import copy
import json
from pathlib import Path

import torch
from s36_mps_feasibility import ACTIVE, GDN, ROOT, digest
from s37_recipe_isolation import evaluate, initialized_head, save_json, sidecar
from s39_matched_exposure import summarize

from gyrorestore import gyrodeblur


class SelectedOutputs(torch.nn.Module):
    """Apply an explicit output mask without changing the underlying head."""

    def __init__(self, head, indices):
        super().__init__()
        self.head = head
        keep = torch.zeros(10)
        keep[list(indices)] = 1
        self.register_buffer("keep", keep)

    def with_scale(self, *args):
        pred, raw = self.head.with_scale(*args)
        return pred * self.keep, raw


def load_samples(source):
    manifest = json.loads((source / "manifest.json").read_text())
    cases = list(dict.fromkeys(int(row["case"]) for row in manifest))
    samples = {"fit": [], "fresh": [], "multi": []}
    for case in cases:
        path = source / f"case-{case}.pt"
        assert digest(path) == path.with_name(path.name + ".sha256").read_text().split()[0]
        rows = torch.load(path, map_location="cpu", weights_only=False)
        assert len(rows) == 5
        samples["fit"].append(rows[0])
        samples["fresh"].append(rows[4])
        samples["multi"].extend(rows[:4])
    return samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    source = ROOT / "benchmarks/s40-multi-corruption"
    samples = load_samples(source)
    checkpoint = source / "multi_last.pt"
    assert (
        digest(checkpoint)
        == checkpoint.with_name(checkpoint.name + ".sha256").read_text().split()[0]
    )
    initial = initialized_head().eval()
    multi = copy.deepcopy(initial)
    multi.load_state_dict(torch.load(checkpoint, weights_only=False)["state_dict"])
    heads = {
        "initial": initial,
        "full": multi,
        "timing": SelectedOutputs(multi, (0,)),
        "bias_alignment": SelectedOutputs(multi, ACTIVE[1:]),
    }
    save_json(
        args.out / "config.json",
        {"checkpoint_sha256": digest(checkpoint), "gdn_sha256": digest(GDN), "source": str(source)},
    )
    for path in (
        Path(__file__),
        Path(__file__).with_name("s37_recipe_isolation.py"),
        Path(__file__).with_name("s39_matched_exposure.py"),
        Path(__file__).parents[1] / "docs/019-hypernet-draft.md",
    ):
        dest = args.out / path.name
        dest.write_bytes(path.read_bytes())
        sidecar(dest)
    backbone = gyrodeblur.load_network(GDN).eval().requires_grad_(False)
    frozen = {k: v.clone() for k, v in backbone.state_dict().items()}
    rows = []
    for split in ("fit", "fresh"):
        rows += evaluate(backbone, heads, samples[split], split, args.out)
    save_json(args.out / "summary.json", summarize(rows, ("full", "timing", "bias_alignment")))
    assert all(torch.equal(v, frozen[k]) for k, v in backbone.state_dict().items())
    save_json(args.out / "status.json", {"complete": True, "backbone_unchanged": True})


if __name__ == "__main__":
    main()
