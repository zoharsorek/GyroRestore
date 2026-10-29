#!/usr/bin/env python3
"""019 §32 Phase B: run 1 (decoupled warm-up, primary arm) then run 2 (joint challenger).

    python examples/s32_run.py --data DIR --v1-root DIR --out DIR --device cuda [--smoke
        [--force-fail ...] [--force-pass ...]]

Steps (decision_<step>.json with SHA-256s, written before the next step reads it; fallbacks only
on a pre-registered gate fail; any error or a step cap stops the run; s31_run's machinery):
  refit      fair global re-fit (45f5c5f) → the fallback (σ, c)
  recipe     warm-up recipe (Lightning, configs/s32) → gate R (config-declared ScriptEvaluator)
  predictor  warm-up predictor folds none / a / b → gates 1a / 1b (on H′ if R passed) and 1c
  hprime     H′ companions of the Phase A records from the frozen RecipeNet (identity if R failed)
  refiner    chain samples on the adopted chain → warm-up refiner → refiner gate (evaluator)
  eval       the decoupled arm: S50, V1, R20 → gates → blind gallery
  joint      merged run-1 heads → joint run (RecipeNet frozen) → the joint arm's S50, V1, R20
  h2h        joint − decoupled on S50 and V1 (paired bootstrap, CI low > 0): the head-to-head
Gate scripts are pinned: each closure must match gyrorestore/training/evaluation/pins.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
import s31_run  # noqa: E402
from s31_run import Stop, py, sha  # noqa: E402

from gyrorestore.training.evaluation import script as audited  # noqa: E402
from gyrorestore.training.evaluation.export import export_heads  # noqa: E402
from gyrorestore.training.merge import write_merged  # noqa: E402

CONFIGS = "gyrorestore.training.configs.s32"
# L4 h, capped at 1.5×. joint (fully joint, 019 §32 smoke 3): ≈ 12.6 h training at the refit
# point + ≈ 2 h eval; with a user cost cap the step's wall clock follows the cap (Run32.__init__)
s31_run.EST_H |= {"hprime": 1.5, "joint": 14.6, "joint_frozen": 14.6, "h2h": 0.1}
TRAINING_STAGES = ("recipe", "predictor", "refiner", "joint")
EVAL_H = 2.0  # the joint arm's S50/V1/R20 eval inside its step
GATE_SCRIPTS = ("s31_recipe.py", "s30_predictor.py", "r27_refiner.py", "s31_eval.py")
SMOKE = [  # tiny budgets: every path runs on CPU (mechanics only)
    "training.max_epochs=1",
    "data.train.batches_per_epoch=2",
    "data.train.batch_size=2",
]


def train_cmd(config: str, run_dir: Path, overrides: list[str], ckpt: Path | None = None,
              device: str = "cuda") -> list[str]:  # fmt: skip
    """`python -m gyrorestore.training.run` for one stage config.

    config: "module[:func]" under configs/s32.
    run_dir: experiment directory.
    overrides: dotted.key=value overrides.
    ckpt: warm start (weights only).
    device: training device.
    Returns: the command.
    """
    cmd = [sys.executable, "-u", "-m", "gyrorestore.training.run", "-c", f"{CONFIGS}.{config}",
           "-d", str(run_dir), "--device", device]  # fmt: skip
    if ckpt is not None:
        cmd += ["--ckpt", str(ckpt)]
    return cmd + ["--override", *overrides]


def export_best(run_dir: Path, model_cfg: dict) -> Path:
    """The run's best checkpoint exported for the gate scripts (recipe.pt, predictor.pt, refiner/).

    run_dir: an experiment directory with selection.json.
    model_cfg: config.model of that run.
    Returns: the export directory.
    """
    sel = json.loads((run_dir / "selection.json").read_text())
    state = torch.load(sel["best_path"], map_location="cpu", weights_only=False)["state_dict"]
    export_heads(state, model_cfg, run_dir / "export", steps=sel["best_step"])
    return run_dir / "export"


class Run32(s31_run.Run):
    """s31_run.Run with the training steps on the Lightning runner and the joint challenger."""

    def __init__(self, args, runner=None, clock=None) -> None:  # noqa: ANN001
        kw = {k: v for k, v in (("runner", runner), ("clock", clock)) if v is not None}
        super().__init__(args, **kw)
        cuda = args.device == "cuda" and not args.smoke
        stages = (*TRAINING_STAGES, *(("joint_frozen",) if args.control else ()))
        missing = [st for st in stages if st not in args.cost_caps]
        if cuda and missing:  # the CostGuard refuses CUDA runs without a cap: fail at the start
            raise Stop(f"--cost-caps missing for {missing} (the user's numbers)")
        for st in ("joint", "joint_frozen"):
            if st in args.cost_caps:  # the step's wall clock covers the user's cap + its eval
                hours = args.cost_caps[st] / args.unit_rate + EVAL_H
                s31_run.EST_H[st] = hours / s31_run.CAP

        for name in GATE_SCRIPTS:  # each gate's transitive closure is pinned before any gate runs
            try:
                audited.check_pins(f"examples/{name}")
            except (RuntimeError, ValueError) as e:
                raise Stop(str(e)) from e

    def overrides(self, extra: list[str] = (), stage: str | None = None) -> list[str]:
        out = [f"paths.tables={self.a.data}", f"paths.chain={self.out / 'chain'}", *extra]
        if self.a.gyro is not None:
            out.append(f"paths.gyro={self.a.gyro}")
        if stage is not None and stage in self.a.cost_caps:  # the user's cap (CostGuard)
            cap = {"units": self.a.cost_caps[stage], "units_per_hour": self.a.unit_rate}
            out.append(f"training.cost_cap={cap}")
        if self.a.smoke:
            out += SMOKE
        return out

    def recipe(self) -> dict:
        run_dir = self.out / "run1_recipe"
        extra = []
        if self.a.smoke:
            extra = ["data.train.batch_sampler.steps=2", "data.train.batch_sampler.batch=2",
                     "eval.0.params.args=['gate-r', '--data', '{paths.tables}', '--ckpt', "
                     "'{ckpt}/recipe.pt', '--record', '{out}/gate_r.json', '--restore', "
                     "'--device', '{device}', '--limit', '2', '--s50-limit', '1']"]  # fmt: skip
        self.run("recipe", [train_cmd("warmup_recipe", run_dir, self.overrides(extra, "recipe"),
                                      device=self.a.device)])  # fmt: skip
        rec = run_dir / "eval" / "gate_r.json"
        ok, why = self.gate(rec, "recipe")
        ckpt = run_dir / "eval" / "gate_r" / "export" / "recipe.pt"
        return self.decide("recipe", {"R_pass": ok, "why": why, "recipe": str(ckpt) if ok else None,
                                      "run": str(run_dir)}, [ckpt, rec])  # fmt: skip

    def predictor(self, recipe: str | None, refit: list) -> dict:
        from gyrorestore.training.config import load_config

        model = load_config(f"{CONFIGS}.warmup_predictor").model.to_dict()
        extra = ["data.train.batch_sampler.steps=2", "data.train.batch_sampler.batch=2"]
        runs = {f: self.out / f"run1_pred_{f}" for f in ("none", "a", "b")}
        fn = {"none": "warmup_predictor", "a": "warmup_predictor:get_config_fold_a",
              "b": "warmup_predictor:get_config_fold_b"}  # fmt: skip
        more = self.overrides(extra if self.a.smoke else [], "predictor")
        self.run("predictor", [train_cmd(fn[f], d, more, device=self.a.device)
                               for f, d in runs.items()])  # fmt: skip
        ckpts = {f: export_best(d, model) / "predictor.pt" for f, d in runs.items()}
        on_h = ["--recipe", recipe] if recipe else []
        cmds = [py("s30_predictor.py", "gate1", "--data", self.a.data, "--fold", f, "--ckpt",
                   ckpts[f], "--record", self.out / f"gate1_{f}.json", "--device", self.a.device,
                   *on_h) for f in ("a", "b")]  # fmt: skip
        cmds.append(py("s30_predictor.py", "gate1c", "--data", self.a.data, "--ckpt",
                       ckpts["none"], "--v1", Path(self.a.data) / "v1", "--root", self.a.v1_root,
                       "--record", self.out / "gate1c.json", "--device", self.a.device, *on_h,
                       *self.limit()))  # fmt: skip
        self.run("predictor", cmds)
        parts = {g: self.gate(self.out / f"{g}.json", "predictor")
                 for g in ("gate1_a", "gate1_b", "gate1c")}  # fmt: skip
        ok = all(p[0] for p in parts.values())
        files = [*ckpts.values(), *(self.out / f"{g}.json" for g in parts)]
        return self.decide("predictor", {
            "P_pass": ok, "gates": {g: {"pass": p, "why": w} for g, (p, w) in parts.items()},
            "predictor": str(ckpts["none"]) if ok else None, "fixed": None if ok else refit,
            "run": str(runs["none"]),
        }, [f for f in files if f.exists()])  # fmt: skip

    def hprime(self, recipe: str | None) -> dict:
        splits = ("train", "val")
        self.run("hprime", [py("s32_hprime.py", "--data", self.a.data, "--split", s, "--recipe",
                               recipe or "identity", "--device", self.a.device)
                            for s in splits])  # fmt: skip
        return self.decide("hprime", {"recipe": recipe or "identity", "splits": list(splits)})

    def refiner(self, recipe: str | None, pred: str | None, fixed: list | None) -> dict:
        chain, run_dir = self.out / "chain", self.out / "run1_refiner"
        n = {"train": 1, "held": 1, "val": 1} if self.a.smoke else {"train": 150, "held": 30,
                                                                    "val": 30}  # fmt: skip
        samples = [("train", n["train"], []), ("held", n["held"], []), ("val", n["val"], [])]
        cmds = [py("s31_chain.py", "--device", self.a.device, "samples", "--split", split,
                   "--frames", k, "--out", chain, *self.chain_args(recipe, pred, fixed, False),
                   *more, *self.limit()) for split, k, more in samples]  # fmt: skip
        extra = []
        if self.a.smoke:
            extra = ["data.train.batch_sampler.steps=2", "data.train.batch_sampler.batch=2"]
        cmds.append(train_cmd("warmup_refiner", run_dir, self.overrides(extra, "refiner"),
                              device=self.a.device))  # fmt: skip
        self.run("refiner", cmds)
        rec = run_dir / "eval" / "refiner_gate.json"
        ok, why = self.gate(rec, "refiner")
        ckpt = run_dir / "eval" / "refiner_gate" / "export" / "refiner" / "last.pt"
        return self.decide("refiner", {"F_pass": ok, "why": why,
                                       "refiner": str(ckpt) if ok else None, "run": str(run_dir)},
                           [ckpt, rec])  # fmt: skip

    def joint(self, frozen: bool = False) -> dict:
        """019 §32 fully joint (user decision 29 Oct): configs/s32/full_joint from the merged run-1
        heads, then its own S50/V1/R20 eval with ITS RecipeNet (gate-time H′ on the numpy path)
        and its recipe-conditioned predictor. frozen: the control arm (auditor): the same run with
        RecipeNet frozen and recipe_mse off, so a win can be told from 2,000 more steps."""
        from gyrorestore.training.config import load_config

        name = "joint_frozen" if frozen else "joint"
        heads = {"recipe": self.read("recipe")["run"], "predictor": self.read("predictor")["run"],
                 "refiner": self.read("refiner")["run"]}  # fmt: skip
        best = {h: json.loads((Path(d) / "selection.json").read_text())["best_path"]
                for h, d in heads.items()}  # fmt: skip
        merged = write_merged(best, self.out / "joint_init.ckpt")
        run_dir = self.out / f"run2_{name}"
        # the real CG cap even in a smoke: a capped forward aborts the run (fail closed)
        extra = ["callbacks.0.params.batches=1"] if self.a.smoke else []
        if frozen:
            extra += ["finetune.freeze_modules=['drunet', 'recipe']",
                      "callbacks.0.params.terms=('table_l1',)"]  # fmt: skip
        self.run(name, [train_cmd("full_joint", run_dir, self.overrides(extra, name),
                                  ckpt=merged, device=self.a.device)])  # fmt: skip
        export = export_best(run_dir, load_config(f"{CONFIGS}.full_joint").model.to_dict())
        ev = self.out / f"eval_{name}"
        common = ["--recipe", export / "recipe.pt",
                  "--predictor", export / "predictor.pt", "--fixed", "49,1",
                  "--refiner", export / "refiner" / "last.pt", "--refit", self.out / "refit.json",
                  "--device", self.a.device, "--root", self.a.v1_root, *self.limit(1)]  # fmt: skip
        cmds = [py("s31_eval.py", "run", "--dataset", d, "--out", ev, *common)
                for d in ("s50", "v1", "r20")]  # fmt: skip
        cmds.append(py("s31_eval.py", "gates", "--out", ev, "--record",
                       self.out / f"eval_{name}.json"))  # fmt: skip
        self.run(name, cmds)
        return self.decide(name, {"init": str(merged), "run": str(run_dir),
                                  "export": str(export), "eval": str(ev)},
                           [merged, self.out / f"eval_{name}.json"])  # fmt: skip

    def h2h(self) -> dict:
        """joint − decoupled per frame on S50 and V1 (the chain arm of each), paired bootstrap."""
        from s30_gates import paired
        from s31_eval import rows_of, table

        out = {}
        for ds in ("s50", "v1"):
            arms = {}
            for arm, ev in (("decoupled", self.out / "eval"), ("joint", self.out / "eval_joint")):
                t = table(rows_of(ev / ds / "rows.jsonl"))
                chain = "full" if any("full" in v for v in t.values()) else "predictor"
                arms[arm] = {f: v[chain]["psnr_db"] for f, v in t.items() if chain in v}
            keys = sorted(set(arms["decoupled"]) & set(arms["joint"]))
            out[ds] = paired([arms["joint"][k] for k in keys], [arms["decoupled"][k] for k in keys])
        ok = all(out[ds]["ci95"][0] > 0 for ds in ("s50", "v1"))
        return self.decide(
            "h2h",
            {
                "joint_beats_decoupled": bool(ok),
                "deltas": out,
                "rule": "S50 and V1 joint − decoupled CI low > 0; then the "
                "blind R20 gallery ≥ 12/20 by both raters (pending)",
            },
        )

    def all(self) -> None:
        refit = self.refit()["fixed"]
        recipe = self.recipe()["recipe"]
        p = self.predictor(recipe, refit)
        self.hprime(recipe)
        f = self.refiner(recipe, p["predictor"], p["fixed"])
        self.evaluate(recipe, p["predictor"], p["fixed"], f["refiner"])
        self.joint()
        if self.a.control:
            self.joint(frozen=True)
        self.h2h()
        print("RUN_DONE", flush=True)


def parse(argv: list[str] | None = None):
    """s31_run's arguments plus --cost-caps STAGE=UNITS (recipe, predictor, refiner, joint and,
    with --control, joint_frozen; CUDA runs refuse without them), --unit-rate (units per L4 hour),
    --gyro (the GyroBlur-Synth dir for the live H′) and --control (the frozen-RecipeNet arm)."""
    import argparse

    extra = argparse.ArgumentParser(add_help=False)
    extra.add_argument("--cost-caps", nargs="*", default=[])
    extra.add_argument("--unit-rate", type=float, default=1.7)
    extra.add_argument("--gyro", type=Path)
    extra.add_argument("--control", action="store_true")
    known, rest = extra.parse_known_args(argv)
    args = s31_run.parse(rest)
    args.cost_caps = {k: float(v) for k, v in (c.split("=", 1) for c in known.cost_caps)}
    args.unit_rate, args.gyro, args.control = known.unit_rate, known.gyro, known.control
    return args


def main(argv: list[str] | None = None) -> int:
    """Parse s31_run's arguments and run the §32 sequence.

    argv: command-line arguments.
    Returns: 0 on RUN_DONE, 1 on a stop.
    """
    run = Run32(parse(argv))
    try:
        run.all()
    except Stop as e:
        print("RUN_STOPPED", e, flush=True)
        return 1
    finally:
        sidecars(run.out)
    return 0


def sidecars(root: Path) -> int:
    """A <file>.sha256 next to every run output that lacks one (macOS "._" files skipped).

    root: the run's output directory.
    Returns: the number of sidecars written.
    """
    files = [f for f in Path(root).rglob("*") if f.is_file() and not f.name.startswith("._")]
    todo = [
        f for f in files if f.suffix != ".sha256" and not f.with_name(f.name + ".sha256").exists()
    ]
    for f in todo:
        f.with_name(f.name + ".sha256").write_text(f"{sha(f)}  {f.name}\n")
    return len(todo)


if __name__ == "__main__":
    sys.exit(main())
