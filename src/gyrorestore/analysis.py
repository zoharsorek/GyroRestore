"""Paired inference on independent groups, with training-seed variation kept separate."""

import numpy as np


def paired_groups(rows: list[dict], *, draws: int = 10000, seed: int = 0) -> dict:
    """Equal-group bootstrap conditional on the evaluated training-seed ensemble.

    Each row has id, independent group, training seed, ours and baseline. Require the
    same IDs and group assignment for each seed. Crossed scene/motion dependence must
    be resolved into independent groups upstream; this is not a multiway bootstrap.
    """
    if not rows or draws < 1 or seed < 0:
        raise ValueError("nonempty paired rows, positive draws and nonnegative seed required")
    keys = [(r["seed"], r["id"]) for r in rows]
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate paired sample within training seed")
    seeds = sorted({r["seed"] for r in rows})
    groups = sorted({r["group"] for r in rows})
    if len(groups) < 2:
        raise ValueError("at least two independent groups required; frames are not replicates")
    assignment = {(r["id"], r["group"]) for r in rows if r["seed"] == seeds[0]}
    if any({(r["id"], r["group"]) for r in rows if r["seed"] == s} != assignment for s in seeds):
        raise ValueError("paired IDs/group assignments must match across training seeds")
    differences = np.array([r["ours"] - r["baseline"] for r in rows], dtype=float)
    if not np.isfinite(differences).all():
        raise ValueError("finite differences required; predeclare handling of perfect PSNR")
    group_seed = np.array(
        [
            [
                np.mean(
                    [
                        d
                        for r, d in zip(rows, differences, strict=True)
                        if r["group"] == g and r["seed"] == s
                    ]
                )
                for g in groups
            ]
            for s in seeds
        ]
    )
    means = group_seed.mean(0)
    rng = np.random.default_rng(seed)
    bootstrap = means[rng.integers(0, len(groups), size=(draws, len(groups)))].mean(1)
    return {
        "groups": len(groups),
        "frames_per_seed": len(assignment),
        "training_seeds": seeds,
        "frame_mean_difference": float(differences.mean()),
        "group_mean_difference": float(means.mean()),
        "lower_one_sided_95": float(np.quantile(bootstrap, 0.05)),
        "upper_one_sided_95": float(np.quantile(bootstrap, 0.95)),
        "training_seed_means": group_seed.mean(1).tolist(),
        "training_seed_sd": float(group_seed.mean(1).std(ddof=1)) if len(seeds) > 1 else None,
        "bootstrap_draws": draws,
        "analysis_seed": seed,
        "estimand": "equal independent groups, conditional on evaluated training seeds",
    }


def holm(pvalues: list[float]) -> list[float]:
    """Holm-adjusted p-values in original hypothesis order, for a frozen family."""
    p = np.asarray(pvalues, dtype=float)
    if p.ndim != 1 or len(p) == 0 or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("p-values must be a nonempty finite vector in [0,1]")
    order = np.argsort(p)
    result = np.empty_like(p)
    result[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return result.tolist()
