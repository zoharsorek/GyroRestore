"""019 §32 ChainLightningModule: one module for the decoupled warm-up heads and the joint run."""

from __future__ import annotations

from collections import deque
from typing import Any

from ml_collections import ConfigDict
from torch import Tensor, nn

from gyrorestore.chain import ChainModel
from gyrorestore.training.base import BaseLightningModule
from gyrorestore.training.losses.chain import ChainLoss
from gyrorestore.training.metrics import build_stage_metrics

MODES = ("recipe", "predictor", "refiner", "joint")
CG_WINDOW, CG_MAX_FAILED = 100, 1  # abort: > 1% of steps in any 100-step window had a failed solve


class CGConvergenceError(RuntimeError):
    """A CG solve did not converge where the §32 rules require it (fail closed, never flag only)."""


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
        self.model = ChainModel.from_config(config.model)
        loss = ChainLoss(dict(config.loss.weights))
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
        Returns: any of "recipe", "params_h", "params_hp", "z1", "x_hat".
        """
        m, out = self.model, {}
        if self.mode == "recipe":
            out["recipe"] = m.predict_recipe(batch.inputs_h, batch.sigma_n, batch.gyro)
        if self.mode in ("predictor", "joint"):
            out["params_h"] = m.predict_params(batch.inputs_h, batch.sigma_n)
        if self.mode == "refiner":
            out["z1"] = batch.z1
            out["x_hat"] = m.refine(batch.s1, batch.z1, batch.r1, batch.light, batch.valid)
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

    def _step(self, batch: Any, stage: str) -> Tensor:
        self.model.cg_stats.clear()
        out = self.outputs(batch)
        if not all(st["forward_converged"] for st in self.model.cg_stats):
            raise CGConvergenceError(f"{stage}: a forward solve hit the {self.cg_steps} cap")
        self._log_cg(stage, "forward_iters")
        self._log_cg(stage, "forward_converged")
        self._log_cg(stage, "forward_iters", reduce="max")
        terms = self.loss_fns["chain"](out, batch)
        total = self.log_terms(terms, self.loss_weights, stage, len(batch))
        for metric in self.metrics[stage].values():
            metric.update(out, batch)
        return total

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

    def training_step(self, batch: Any, batch_idx: int) -> Tensor:
        return self._step(batch, "train")

    def validation_step(self, batch: Any, batch_idx: int) -> Tensor:
        return self._step(batch, "val")

    def _log_metrics(self, stage: str) -> None:
        for name, metric in self.metrics[stage].items():
            # chain metrics skip batches without their inputs, so update_count alone can mislead
            if metric.update_count and getattr(metric, "n", 1):
                value = metric.compute()
                items = value.items() if isinstance(value, dict) else [(name, value)]
                for key, v in items:
                    self.log(f"{stage}/{key}", float(v))
            metric.reset()

    def on_train_epoch_end(self) -> None:
        self._log_metrics("train")

    def on_validation_epoch_end(self) -> None:
        self._log_metrics("val")

    def on_test_epoch_end(self) -> None:
        self._log_metrics("test")
