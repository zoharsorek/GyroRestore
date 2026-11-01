"""019 §32 ChainLightningModule: one module for the decoupled warm-up heads and the joint run."""

from __future__ import annotations

import json
from collections import deque
from pathlib import Path
from typing import Any

import torch
from ml_collections import ConfigDict
from torch import Tensor, nn

from gyrorestore.chain import ChainModel
from gyrorestore.training.base import BaseLightningModule
from gyrorestore.training.losses.chain import ChainLoss
from gyrorestore.training.metrics import build_stage_metrics

MODES = ("recipe", "predictor", "refiner", "joint", "full_joint")
EMPTY_SUPPORT_MAX = 0.01  # fully joint: H fallbacks (empty live support) allowed per epoch
CG_WINDOW, CG_MAX_FAILED = 100, 1  # abort: > 1% of steps in any 100-step window had a failed solve
# 019 §32 task-level run (auditor-approved): skipped non-finite steps abort the run when > 1 % of an
# epoch, 3 in a row, or any within the first 50 steps (so far every non-finite value was a bug)
NONFINITE_SHARE, NONFINITE_RUN, NONFINITE_EARLY = 0.01, 3, 50
LOSS_AREA_FLAG, LOSS_AREA_ABORT = 0.8, 0.5  # epoch-mean share of the inner box in the loss
RATIO_FLAG, RATIO_EPOCHS = 3.0, 2  # refiner |x̂ − z1| inside / outside light, consecutive epochs
NEAR_CAP_SIGMA, NEAR_CAP_FLAG = 100.0, 0.2  # σ within one grid step of the cap (140)
NEAR_LIGHT_PX = 8  # "near" light stratum: within 8 px of the light mask
SIGMA_EDGE_FLAG = 0.05  # share of samples with σ within 1 % of its range ends (10, the cap)
TILE_FLAG = 0.10  # epoch-mean share of the loss area dropped by the tile mask (2× the 4.9 %)


class CGConvergenceError(RuntimeError):
    """A CG solve did not converge where the §32 rules require it (fail closed, never flag only)."""


class NonFiniteError(RuntimeError):
    """Non-finite losses beyond the pre-registered skip allowance (019 §32 task-level run)."""


class LossAreaError(RuntimeError):
    """The inner-box loss mask collapsed (train epoch mean below LOSS_AREA_ABORT)."""


class ChainLightningModule(BaseLightningModule):
    """Trains the §32 chain heads; config.chain.mode picks the path, config.loss.weights the terms.

    recipe: RecipeNet on maps on H (recipe_mse). predictor: (σ, c) on maps on H (table_l1).
    refiner: the refiner on cached s1/z1/r1 (image_l1). joint: (σ, c) on maps on H′, the 1-stage
    pipeline on H′ and the refiner (image_l1), plus the table_l1 anchor on maps on H.
    """

    checkpoint_excluded = ("model.drunet.",)  # pinned by checkpoint SHA, loaded at construction

    def __init__(self, config: ConfigDict) -> None:
        """Build the model, loss, per-stage metrics and optimizer config.

        config: the experiment config (model, loss.weights, chain, finetune, metrics, training).
        """
        super().__init__()
        self.config = config
        self.mode = config.chain.mode
        if self.mode not in MODES:
            raise ValueError(f"chain.mode {self.mode!r} not in {MODES}")
        self.cg_steps = int(config.chain.get("cg_steps", 300))
        self.cg_failed: deque[bool] = deque(maxlen=CG_WINDOW)  # per train step: any solve failed
        self.empty_support: dict[str, list[int]] = {}  # stage -> [fallbacks, samples] this epoch
        self.inner = config.chain.get("inner")  # loss on the central inner² box (task-level run)
        self.monitor: dict[str, dict[str, list[float]]] = {}  # stage -> per-sample values
        self.nonfinite, self.nonfinite_run, self.train_steps = 0, 0, 0
        self.ratio_streak = 0
        self.model = ChainModel.from_config(config.model)
        loss = ChainLoss(dict(config.loss.weights), tables=bool(config.loss.get("tables", True)))
        self.loss_fns = nn.ModuleDict({"chain": loss})
        self.loss_weights = loss.weights  # shared: AuxWeightCalibration updates both
        self.metrics = build_stage_metrics(config.get("metrics", []))
        self.optim_cfg = config.training.optim
        self.scheduler_cfg = config.training.get("scheduler")
        finetune = config.get("finetune", ConfigDict())
        self.frozen = tuple(finetune.get("freeze_modules", ()))
        for name in self.frozen:
            getattr(self.model, name).requires_grad_(False)

    def train(self, mode: bool = True) -> ChainLightningModule:
        super().train(mode)
        for name in self.frozen:
            getattr(self.model, name).eval()
        return self

    def transfer_batch_to_device(self, batch: Any, device: Any, dataloader_idx: int) -> Any:
        return batch.to(device) if hasattr(batch, "to") else batch

    def outputs(self, batch: Any) -> dict[str, Any]:
        """The configured path's predictions.

        batch: a ChainBatch.
        Returns: any of "recipe", "params_h", "params_hp", "z1", "x_hat"; full_joint also
        "empty_support" (samples that fell back to H: the live H′ left no valid pixel).
        """
        m, out = self.model, {}
        if self.mode == "recipe":
            out["recipe"] = m.predict_recipe(batch.inputs_h, batch.sigma_n, batch.gyro)
        if self.mode in ("predictor", "joint"):
            out["params_h"] = m.predict_params(batch.inputs_h, batch.sigma_n)
        if self.mode == "refiner":
            out["z1"] = batch.z1
            out["x_hat"] = m.refine(batch.s1, batch.z1, batch.r1, batch.light, batch.valid)
        if self.mode == "full_joint":
            out |= self._full_joint(batch)
        if self.mode == "joint":
            # σ_n of the frame on H′ (its support differs from H's); H's if no companion
            sigma_hp = getattr(batch, "sigma_n_hp", None)
            sigma_hp = batch.sigma_n if sigma_hp is None else sigma_hp
            log_sigma, log_c = m.predict_params(batch.inputs_hp, sigma_hp)
            z1, s1, r1 = m.restore_batch(
                batch.y,
                batch.ops,
                batch.support,
                sigma_hp,
                log_sigma,
                log_c,
                batch.sigma_u_q,
                self.cg_steps,
            )
            out["params_hp"], out["z1"] = (log_sigma, log_c), z1
            out["x_hat"] = m.refine(s1, z1, r1, batch.light, batch.valid)
        return out

    def _full_joint(self, batch: Any) -> dict[str, Any]:
        """019 §32 fully joint (user decision 29 Oct): RecipeNet → live H′ (hprime, differentiable)
        → predictor on the H maps + RecipeNet's outputs (user choice (a)) → implicit solve with the
        pose gradient → DRUNet → refiner; r1's value on the live H′, its pose gradient cut (b)."""
        m = self.model
        recipe = m.predict_recipe(batch.inputs_h, batch.sigma_n, batch.gyro)
        log_sigma, log_c = m.predict_params(batch.inputs_h, batch.sigma_n, recipe)
        ops, poses, support, valid, empty = self._live_operators(batch, recipe)
        z1, s1, r1 = m.restore_batch(batch.y, ops, support, batch.sigma_n, log_sigma, log_c,
                                     batch.sigma_u_q, self.cg_steps, poses=poses)  # fmt: skip
        out = {"recipe": recipe, "params_h": (log_sigma, log_c), "z1": z1, "empty_support": empty,
               "x_hat": m.refine(s1, z1, r1, batch.light, valid)}  # fmt: skip
        if self.inner:  # inner box ∧ live support inside the window; light pixels stay in
            from gyrorestore.training.datasets.frames import inner_box

            box = inner_box(valid.shape[-1], int(self.inner)).to(valid.device)
            area = (valid > 0) & box  # loss_area's flag/abort are on this, before the tile mask
            tiles = getattr(batch, "tile_ok", None)
            out["area_mask"] = area
            out["loss_mask"] = area if tiles is None else area & tiles[:, None]
        return out

    def _live_operators(self, batch: Any, recipe: Tensor) -> tuple[list, list, Tensor, Tensor, int]:
        """Per sample: H′ poses from hprime (graph to `recipe`), a cached crop operator on their
        detached values, the support (valid ∧ ¬light, no grad). A sample whose H′ leaves no
        valid pixel falls back to its H (no recipe gradient) and is counted."""
        from gyrorestore import hprime
        from gyrorestore.operator import MotionBlur, valid_mask
        from gyrorestore.training.datasets.chain import CROP_CACHE_ENTRIES

        size = tuple(batch.y.shape[-2:])
        ops, poses, supports, valids, empty = [], [], [], [], 0
        for i, g in enumerate(batch.geometry):
            h, w = hprime.poses(g, recipe[i])
            h, w = h.float().to(self.device), w.float().to(self.device)
            valid = valid_mask(h.detach(), w, size)
            support = valid & (batch.light[i, 0] == 0)
            if not support.any():  # ponytail: fall back to H rather than drop the sample
                empty += 1
                ops.append(batch.ops[i])
                poses.append(None)
                supports.append(batch.support[i])
                valids.append(batch.valid[i])
                continue
            op = MotionBlur(h.detach(), w, size, mask=valid, cache_entries=CROP_CACHE_ENTRIES,
                            gather_adjoint=True)  # fmt: skip
            ops.append(op)
            poses.append(h)
            supports.append(support)
            valids.append(valid[None].float())
        return ops, poses, torch.stack(supports), torch.stack(valids), empty

    def configure_gradient_clipping(self, optimizer: Any, gradient_clip_val: Any = None,
                                    gradient_clip_algorithm: Any = None) -> None:  # fmt: skip
        """Per param group: a group spec's "clip" (max L2 norm) clips that group alone; the pre-clip
        norm and whether it clipped are logged per group ("name"), so the clipped fraction is the
        epoch mean. Groups without "clip" fall back to the trainer's global setting."""
        for i, group in enumerate(optimizer.param_groups):
            name = group.get("name", str(i))
            params = [q for q in group["params"] if q.grad is not None]
            if not params or group.get("clip") is None:
                continue
            norm = torch.nn.utils.clip_grad_norm_(params, group["clip"])
            self.log(f"train/grad_norm/{name}", norm, on_step=True, on_epoch=True)
            self.log(f"train/clipped/{name}", (norm > group["clip"]).float(), on_epoch=True)
        if gradient_clip_val:
            self.clip_gradients(optimizer, gradient_clip_val, gradient_clip_algorithm)

    def _step(self, batch: Any, stage: str) -> Tensor:
        self.model.cg_stats.clear()
        out = self.outputs(batch)
        if not all(st["forward_converged"] for st in self.model.cg_stats):
            raise CGConvergenceError(f"{stage}: a forward solve hit the {self.cg_steps} cap")
        if "empty_support" in out:
            self.log(f"{stage}/empty_support", float(out["empty_support"]), on_epoch=True,
                     reduce_fx="sum", batch_size=len(batch))  # fmt: skip
            counts = self.empty_support.setdefault(stage, [0, 0])
            counts[0] += out["empty_support"]
            counts[1] += len(batch)
        self._log_cg(stage, "forward_iters")
        self._log_cg(stage, "forward_converged")
        self._log_cg(stage, "forward_iters", reduce="max")
        terms = self.loss_fns["chain"](out, batch)
        total = self.log_terms(terms, self.loss_weights, stage, len(batch))
        for metric in self.metrics[stage].values():
            metric.update(out, batch)
        if "loss_mask" in out:
            self._collect(stage, out, batch)
        if stage == "val" and "area_mask" in out:  # every epoch "with and without" the tile mask
            from gyrorestore.training.losses.chain import masked_l1

            untiled = masked_l1(out["x_hat"], batch.sharp, out["area_mask"])
            self.log("val/loss/image_l1_untiled", untiled, on_epoch=True, batch_size=len(batch))
        return total, out

    @torch.no_grad()
    def _collect(self, stage: str, out: dict[str, Any], batch: Any) -> None:
        """Per-sample monitor values (019 §32 task-level run; logged by stratum, never pooled into
        selection): loss area; val also error by light stratum, PSF length, the refiner's
        correction inside vs outside light and σ near the cap."""
        mask = out["loss_mask"][:, 0]
        rec = self.monitor.setdefault(stage, {})
        before = out.get("area_mask", out["loss_mask"])[:, 0].flatten(1).float().sum(1)
        rec.setdefault("loss_area", []).extend((before / float(self.inner) ** 2).tolist())
        kept = mask.flatten(1).float().sum(1)
        rec.setdefault("tile_masked", []).extend(
            (1 - kept / before).where(before > 0, torch.nan).tolist()
        )
        log_s, log_c = (t.detach().float() for t in out["params_h"])  # σ ×1/255
        rec.setdefault("log_sigma", []).extend(log_s.tolist())
        rec.setdefault("log_c_sigma2", []).extend((log_c + 2 * log_s).tolist())
        cap = self.model.predictor.sigma_max
        edge = (log_s.exp() <= 10 * 1.01) | (log_s.exp() >= cap * 0.99)
        rec.setdefault("sigma_edge", []).extend(edge.float().tolist())
        if stage != "val":
            return
        from torch.nn import functional as F

        err = (out["x_hat"] - batch.sharp).abs().mean(1)
        corr = (out["x_hat"] - out["z1"]).abs().mean(1)
        light = batch.light[:, 0] > 0
        k = 2 * NEAR_LIGHT_PX + 1
        near = F.max_pool2d(light[:, None].float(), k, 1, NEAR_LIGHT_PX)[:, 0].bool() & ~light
        strata = {"light_in": light, "light_near": near, "light_far": ~light & ~near}

        def mean(v: Tensor, m: Tensor) -> list[float]:
            n = m.flatten(1).sum(1)
            s_ = (v * m).flatten(1).sum(1)
            return [float(a / b) if b else float("nan") for a, b in zip(s_, n, strict=True)]

        for name, m in strata.items():
            rec.setdefault(name, []).extend(mean(err, m & mask))
        rec.setdefault("err", []).extend(mean(err, mask))
        rec.setdefault("corr_in", []).extend(mean(corr, light & mask))
        rec.setdefault("corr_out", []).extend(mean(corr, ~light & mask))
        if batch.psf_mean is not None:
            rec.setdefault("psf_mean", []).extend(batch.psf_mean.tolist())
        log_sigma = out["params_h"][0]
        rec.setdefault("near_cap", []).extend((log_sigma.exp() >= NEAR_CAP_SIGMA).float().tolist())

    def _flag(self, kind: str, **values: Any) -> None:
        """FLAG line on stdout and <run>/flags.jsonl (to the auditor and the user; not an abort)."""
        record = {"flag": kind, "step": int(self.global_step), "epoch": int(self.current_epoch)}
        record |= values
        print("FLAG", json.dumps(record), flush=True)
        root = Path(self.trainer.default_root_dir)
        with (root / "flags.jsonl").open("a") as f:
            f.write(json.dumps(record) + "\n")

    def _report(self, stage: str) -> None:
        """Log the epoch's monitor values and apply the pre-registered flags and aborts."""
        rec = self.monitor.pop(stage, None)
        if not rec or self.trainer.sanity_checking:
            return
        nanmean = lambda v: float(torch.tensor(v).nanmean()) if v else float("nan")  # noqa: E731
        area = nanmean(rec["loss_area"])
        self.log(f"{stage}/monitor/loss_area", area)
        if stage == "train" and area < LOSS_AREA_ABORT:
            raise LossAreaError(f"train loss area {area:.3f} < {LOSS_AREA_ABORT}")
        if area < LOSS_AREA_FLAG:
            self._flag("loss_area", stage=stage, value=area)
        for name in ("log_sigma", "log_c_sigma2"):  # the valley (σ) and its well-set direction
            values = torch.tensor(rec[name])
            self.log(f"{stage}/predictor/{name}_mean", float(values.mean()))
            self.log(
                f"{stage}/predictor/{name}_std", float(values.std()) if len(values) > 1 else 0.0
            )
        edge = nanmean(rec["sigma_edge"])
        self.log(f"{stage}/predictor/sigma_edge", edge)
        if edge > SIGMA_EDGE_FLAG:
            self._flag("sigma_edge", stage=stage, value=edge)
        tiled = nanmean(rec["tile_masked"])
        self.log(f"{stage}/monitor/tile_masked_share", tiled)
        if tiled > TILE_FLAG:
            self._flag("tile_masked_share", stage=stage, value=tiled)
        if stage != "val":
            return
        for name in ("light_in", "light_near", "light_far"):
            self.log(f"val/strata/{name}", nanmean(rec[name]))
        if rec.get("psf_mean"):  # frames by PSF-length tercile of this val set
            psf, err = torch.tensor(rec["psf_mean"]), torch.tensor(rec["err"])
            cuts = torch.quantile(psf, torch.tensor([1 / 3, 2 / 3]))
            tercile = torch.bucketize(psf, cuts)
            for t in range(3):
                self.log(f"val/strata/psf_t{t + 1}", float(err[tercile == t].nanmean()))
        inside, outside = nanmean(rec["corr_in"]), nanmean(rec["corr_out"])
        ratio = inside / outside if outside > 0 else float("nan")
        self.log("val/monitor/correction_ratio", ratio)
        self.ratio_streak = self.ratio_streak + 1 if ratio > RATIO_FLAG else 0
        if self.ratio_streak >= RATIO_EPOCHS:
            self._flag("correction_ratio", value=ratio, epochs=self.ratio_streak)
        near = nanmean(rec["near_cap"])
        self.log("val/monitor/sigma_near_cap", near)
        if near > NEAR_CAP_FLAG:
            self._flag("sigma_near_cap", value=near)

    def _log_cg(self, stage: str, key: str, reduce: str = "mean") -> None:
        values = [float(st[key]) for st in self.model.cg_stats if key in st]
        if not values:
            return
        if reduce == "max":  # the epoch's worst solve
            self.log(f"{stage}/cg/{key}_max", max(values), on_step=False, on_epoch=True,
                     reduce_fx="max", batch_size=len(values))  # fmt: skip
        else:
            self.log(f"{stage}/cg/{key}", sum(values) / len(values), on_step=stage == "train",
                     on_epoch=True, batch_size=len(values))  # fmt: skip

    def on_train_batch_end(self, outputs: Any, batch: Any, batch_idx: int) -> None:
        keys = ("refine_iters", "refine_converged", "adjoint_iters", "adjoint_converged")
        for key in keys:  # known only after backward
            self._log_cg("train", key)
        if self.model.cg_stats:
            ok = ("forward_converged", "refine_converged", "adjoint_converged")
            self.cg_failed.append(
                not all(st.get(k, True) for st in self.model.cg_stats for k in ok)
            )
            if sum(self.cg_failed) > CG_MAX_FAILED:
                raise CGConvergenceError(
                    f"{sum(self.cg_failed)} of the last {len(self.cg_failed)} steps had a CG solve "
                    f"that did not converge (limit {CG_MAX_FAILED} per {CG_WINDOW})"
                )

    def training_step(self, batch: Any, batch_idx: int) -> Tensor | None:
        total = self._step(batch, "train")[0]
        self.train_steps += 1
        finite = bool(torch.isfinite(total))
        self.log("train/nonfinite_steps", float(not finite), on_step=False, on_epoch=True,
                 reduce_fx="sum", batch_size=len(batch))  # fmt: skip
        if finite:
            self.nonfinite_run = 0
            return total
        # skip the step (returning None: no backward, no optimizer step); fail closed past the rule
        self.nonfinite += 1
        self.nonfinite_run += 1
        boxes = batch.box.tolist() if batch.box is not None else [None] * len(batch)
        samples = [(int(c), int(d), b) for c, d, b in zip(batch.case, batch.draw, boxes,
                                                          strict=True)]  # fmt: skip
        self._flag("nonfinite_skip", samples=samples)
        if self.trainer.accumulate_grad_batches > 1:
            raise NonFiniteError("a skipped step under gradient accumulation (not supported)")
        if self.global_step < NONFINITE_EARLY or self.nonfinite_run >= NONFINITE_RUN:
            raise NonFiniteError(f"non-finite loss at step {self.global_step} "
                                 f"({self.nonfinite_run} in a row): {samples}")  # fmt: skip
        return None

    def validation_step(self, batch: Any, batch_idx: int) -> dict[str, Tensor]:
        total, out = self._step(batch, "val")
        x_hat = out.get("x_hat")  # for ValImagePairs
        return {"loss": total} | ({} if x_hat is None else {"x_hat": x_hat.detach()})

    def _log_metrics(self, stage: str) -> None:
        for name, metric in self.metrics[stage].items():
            # chain metrics skip batches without their inputs, so update_count alone can mislead
            if metric.update_count and getattr(metric, "n", 1):
                value = metric.compute()
                items = value.items() if isinstance(value, dict) else [(name, value)]
                for key, v in items:
                    self.log(f"{stage}/{key}", float(v))
            metric.reset()

    def _check_empty_support(self, stage: str) -> None:
        """Fail closed: > EMPTY_SUPPORT_MAX of an epoch's samples fell back to H (auditor)."""
        empty, total = self.empty_support.pop(stage, [0, 0])
        if total and empty > EMPTY_SUPPORT_MAX * total:
            raise RuntimeError(f"{stage}: {empty}/{total} samples' live H′ left no valid pixel")

    def on_train_epoch_end(self) -> None:
        self._log_metrics("train")
        self._check_empty_support("train")
        self._report("train")
        skipped, steps = self.nonfinite, self.train_steps
        self.nonfinite, self.train_steps = 0, 0
        if steps and skipped > NONFINITE_SHARE * steps:
            raise NonFiniteError(f"{skipped}/{steps} steps of the epoch had a non-finite loss")

    def on_validation_epoch_end(self) -> None:
        self._log_metrics("val")
        self._check_empty_support("val")
        self._report("val")

    def on_test_epoch_end(self) -> None:
        self._log_metrics("test")
