#!/usr/bin/env python3
"""019 §31 Phase B orchestrator (plan 1ef1dc5, audit e13d191): one machine, sequential steps.

    python examples/s31_run.py --data DIR --v1-root DIR --out DIR --device cuda [--smoke
        [--force-fail recipe|predictor ...]]

--data holds the Phase A shards (train_NNN, held_NNN, train_inputs_NNN, …) and v1/v1cal_000.pt.
Steps, each closed by a decision record (decision_<step>.json, with the SHA-256 of every file it
rests on) written BEFORE the next step reads it back from disk (auditor Q5):
  refit      fair global re-fit (pre-registered 45f5c5f baseline arm) → the fallback (σ, c)
  recipe     RecipeNet train → gate R (restore_pnp) → R_pass; fail → no RecipeNet downstream
  predictor  folds a, b, none → gate 1 a/b (on H′ if R_pass) + gate 1c → P_pass; fail → refit
  refiner    samples on the adopted chain → train → refiner gate → F_pass; fail → no refiner
  eval       S50, V1, R20 on the adopted chain → gates → blind gallery
Fallbacks fire ONLY on a pre-registered gate fail; any non-zero exit stops the run; each step is
capped at 1.5 × its L4 estimate (a cap hit stops the run, leaving everything written).
--smoke: tiny sizes so every path runs on CPU; --force-fail exercises the fallback branches.
"""

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

EX = Path(__file__).parent
EST_H = {
    "refit": 0.5,
    "recipe": 1.5,
    "predictor": 1.5,
    "refiner": 4.0,
    "eval": 2.0,
    "gallery": 0.1,
}  # L4 h
CAP = 1.5
SMOKE_CAP_S = 3600
STEPS = {  # (full, smoke): RecipeNet / predictor / refiner training steps
    "recipe": (6000, 3),
    "predictor": (4000, 3),
    "refiner": (2000, 3),  # §27 approved pilot (537b8b3/eaf7186): 2,000 steps, batch 16
}
BATCH = (32, 2)
REFIT_GRID = (["35", "49", "70", "100", "140"], ["0.1", "0.15", "0.25", "0.35", "0.5", "1.0"])
SMOKE_GRID = (["49", "70"], ["0.35", "1.0"])  # mechanics only: 2 × 2 on 1 frame

# Fork F confirmed (27 Oct): the refiner's train and gate commands on the chain samples. They
# match r27_refiner.py's CLI as of 27 Oct (train --arm refiner, base e1 = train_e1; gate writes
# "clean_no_harm_pass", §27 rules 537b8b3/eaf7186); replace if fork F reports otherwise.
REFINER_TRAIN = ["r27_refiner.py", "--device", "{device}", "train", "--arm", "refiner",
                 "--data", "{chain}", "--steps", "{steps}", "--out", "{out}/refiner"]  # fmt: skip
REFINER_GATE = ["r27_refiner.py", "--device", "{device}", "gate", "--data", "{chain}", "--ckpt",
                "{out}/refiner/last.pt", "--record", "{out}/refiner_gate.json"]  # fmt: skip


class Stop(Exception):
    """Ends the run: a non-zero exit or a step cap (never a gate fail)."""


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def py(script, *args):
    return [sys.executable, "-u", str(EX / script), *map(str, args)]


class Run:
    def __init__(self, args, runner=subprocess.run, clock=time.monotonic):
        self.a, self.runner, self.clock = args, runner, clock
        self.out = Path(args.out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.size = 1 if args.smoke else 0  # index into (full, smoke) pairs

    def steps(self, name):
        return STEPS[name][self.size]

    def run(self, step, cmds):
        """Run cmds in order under the step's cap; a non-zero exit or the cap raises Stop."""
        cap = SMOKE_CAP_S if self.a.smoke else CAP * EST_H[step] * 3600
        deadline = self.clock() + cap
        for cmd in cmds:
            left = deadline - self.clock()
            if left <= 0:
                raise Stop(f"CAP {step} ({cap / 3600:.2f} h)")
            print("RUN", step, " ".join(map(str, cmd)), flush=True)
            try:
                done = self.runner(cmd, timeout=left)
            except subprocess.TimeoutExpired as e:
                raise Stop(f"CAP {step} ({cap / 3600:.2f} h)") from e
            if done.returncode:
                raise Stop(f"FAIL {step}: exit {done.returncode}: {' '.join(map(str, cmd))}")

    def decide(self, step, record, files=()):
        """Write decision_<step>.json (atomic) with SHA-256s, then return it as read from disk."""
        record = record | {"step": step, "smoke": self.a.smoke,
                           "sha256": {str(f): sha(f) for f in files}}  # fmt: skip
        path = self.out / f"decision_{step}.json"
        path.with_suffix(".tmp").write_text(json.dumps(record, indent=1) + "\n")
        path.with_suffix(".tmp").replace(path)
        print("DECISION", step, json.dumps({k: v for k, v in record.items() if k != "sha256"}),
              flush=True)  # fmt: skip
        return self.read(step)

    def read(self, step):
        return json.loads((self.out / f"decision_{step}.json").read_text())

    def gate(self, path, step):
        """A gate record's "pass" (missing record = fail, e.g. gate 1's empty band; recorded).
        Smoke only: --force-fail / --force-pass override it to exercise both branches."""
        if step in self.a.force_fail:
            return False, "forced (smoke)"
        if step in self.a.force_pass:
            return True, "forced pass (smoke)"
        if not Path(path).exists():
            return False, "no record (empty band or gate skipped)"
        rec = json.loads(Path(path).read_text())
        ok = next((rec[k] for k in ("pass", "R_pass", "clean_no_harm_pass") if k in rec), None)
        assert isinstance(ok, bool), f"{path} has no boolean pass"
        return ok, "gate"

    def limit(self, n=2):
        return ["--limit", str(n)] if self.a.smoke else []

    # --- steps -------------------------------------------------------------------------------
    def refit(self):
        rec = self.out / "refit.json"
        cmd = py(
            "r30_trust.py",
            "--device",
            self.a.device,
            "fit",
            "--arm",
            "uniform",
            "--regime",
            "fair",
            "--grid",
            *(SMOKE_GRID if self.a.smoke else REFIT_GRID)[0],
            "--c-grid",
            *(SMOKE_GRID if self.a.smoke else REFIT_GRID)[1],
            "--record",
            rec,
        )
        self.run("refit", [cmd + (["--frames", "1"] if self.a.smoke else [])])  # fmt: skip
        r = json.loads(rec.read_text())
        point = [r["sigma_star_255"], r["c"]]
        return self.decide("refit", {"fixed": point, "edges_unresolved": r["edges_unresolved"]},
                           [rec])  # fmt: skip

    def recipe(self):
        ckpt, rec = self.out / "recipe" / "recipe.pt", self.out / "gate_r.json"
        self.run("recipe", [
            py("s31_recipe.py", "train", "--data", self.a.data, "--out", ckpt.parent,
               "--steps", self.steps("recipe"), "--batch", BATCH[self.size]),
            py("s31_recipe.py", "gate-r", "--data", self.a.data, "--ckpt", ckpt, "--record", rec,
               "--restore", "--device", self.a.device, *self.limit(),
               *(["--s50-limit", "1"] if self.a.smoke else [])),
        ])  # fmt: skip
        ok, why = self.gate(rec, "recipe")
        rec_ = {"R_pass": ok, "why": why, "recipe": str(ckpt) if ok else None}
        return self.decide("recipe", rec_, [ckpt, rec])

    def predictor(self, recipe, refit):
        ckpts = {f: self.out / f"pred_{f}" / "predictor.pt" for f in ("a", "b", "none")}
        on_h = ["--recipe", recipe] if recipe else []
        cmds = [py("s30_predictor.py", "train", "--data", self.a.data, "--fold", f, "--steps",
                   self.steps("predictor"), "--batch", BATCH[self.size], "--out", c.parent)
                for f, c in ckpts.items()]  # fmt: skip
        cmds += [py("s30_predictor.py", "gate1", "--data", self.a.data, "--fold", f, "--ckpt",
                    ckpts[f], "--record", self.out / f"gate1_{f}.json", "--device", self.a.device,
                    *on_h) for f in ("a", "b")]  # fmt: skip
        cmds.append(
            py(
                "s30_predictor.py",
                "gate1c",
                "--data",
                self.a.data,
                "--ckpt",
                ckpts["none"],
                "--v1",
                Path(self.a.data) / "v1",
                "--root",
                self.a.v1_root,
                "--record",
                self.out / "gate1c.json",
                "--device",
                self.a.device,
                *on_h,
                *self.limit(),
            )
        )
        self.run("predictor", cmds)  # fmt: skip
        parts = {g: self.gate(self.out / f"{g}.json", "predictor") for g in ("gate1_a", "gate1_b",
                                                                        "gate1c")}  # fmt: skip
        ok = all(p[0] for p in parts.values())
        files = [*ckpts.values(), *(self.out / f"{g}.json" for g in parts)]
        return self.decide("predictor", {
            "P_pass": ok, "gates": {g: {"pass": p, "why": w} for g, (p, w) in parts.items()},
            "predictor": str(ckpts["none"]) if ok else None,
            "fixed": None if ok else refit,
        }, [f for f in files if f.exists()])  # fmt: skip

    def chain_args(self, recipe, pred, fixed, refiner=None):
        fixed = fixed or [49, 1.0]  # unused by the chain when a predictor is given
        out = ["--recipe", recipe or "none", "--predictor", pred or "none",
               "--fixed", f"{fixed[0]},{fixed[1]}"]  # fmt: skip
        return out + (["--refiner", refiner or "none"] if refiner is not False else [])

    def refiner(self, recipe, pred, fixed):
        chain = self.out / "chain"
        fill = {"device": self.a.device, "chain": chain, "steps": self.steps("refiner"),
                "out": self.out}  # fmt: skip
        frames = {"train": 1, "held": 1} if self.a.smoke else {"train": 150, "held": 30}  # = s27
        cmds = [
            py(
                "s31_chain.py",
                "--device",
                self.a.device,
                "samples",
                "--split",
                split,
                "--frames",
                frames[split],
                "--out",
                chain,
                *self.chain_args(recipe, pred, fixed, False),
                *self.limit(),
            )
            for split in ("train", "held")
        ]  # fmt: skip
        cmds += [py(*(t.format(**fill) for t in tpl)) for tpl in (REFINER_TRAIN, REFINER_GATE)]
        self.run("refiner", cmds)
        ok, why = self.gate(self.out / "refiner_gate.json", "refiner")
        ckpt = self.out / "refiner" / "last.pt"
        return self.decide("refiner", {"F_pass": ok, "why": why,
                                       "refiner": str(ckpt) if ok else None},
                           [ckpt, self.out / "refiner_gate.json"])  # fmt: skip

    def evaluate(self, recipe, pred, fixed, refiner):
        ev = self.out / "eval"
        common = [*self.chain_args(recipe, pred, fixed, refiner), "--refit",
                  self.out / "refit.json", "--device", self.a.device, "--root", self.a.v1_root,
                  *self.limit(1)]  # fmt: skip
        cmds = [py("s31_eval.py", "run", "--dataset", d, "--out", ev, *common)
                for d in ("s50", "v1", "r20")]  # fmt: skip
        cmds.append(py("s31_eval.py", "gates", "--out", ev, "--record", self.out / "eval.json"))
        self.run("eval", cmds)
        # §27: a refiner failing S50/V1 no-harm vs its base leaves the blind gallery
        no_harm = json.loads((self.out / "eval.json").read_text()).get("refiner_no_harm")
        arm = "full" if refiner is not None and no_harm is not False else "predictor"
        self.run("gallery", [py("s31_eval.py", "gallery", "--out", ev, "--gallery",
                                self.a.gallery_src, "--chain-arm", arm)])  # fmt: skip
        return self.decide("eval", {"record": str(self.out / "eval.json")},
                           [self.out / "eval.json"])  # fmt: skip

    def all(self):
        refit = self.refit()["fixed"]
        self.recipe()
        recipe = self.read("recipe")["recipe"]
        self.predictor(recipe, refit)
        p = self.read("predictor")
        self.refiner(recipe, p["predictor"], p["fixed"])
        f = self.read("refiner")
        self.evaluate(recipe, p["predictor"], p["fixed"], f["refiner"])
        print("RUN_DONE", flush=True)


def parse(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--v1-root", type=Path, required=True)
    parser.add_argument(
        "--gallery-src",
        type=Path,
        default=Path("/Volumes/PortableSSD/Zohar Research/benchmarks/r20-gallery"),
        help="{scene}_blurry.png and {scene}_b6.png (GyroDeblurNet, labelled)",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--force-fail", nargs="*", default=[],
                        choices=("recipe", "predictor", "refiner"))  # fmt: skip
    parser.add_argument("--force-pass", nargs="*", default=[],
                        choices=("recipe", "predictor", "refiner"))  # fmt: skip
    args = parser.parse_args(argv)
    if (args.force_fail or args.force_pass) and not args.smoke:
        parser.error("--force-fail / --force-pass exist only with --smoke")
    return args


def main(argv=None, runner=subprocess.run):
    run = Run(parse(argv), runner)
    try:
        run.all()
    except Stop as e:
        print("RUN_STOPPED", e, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
