"""Named evaluator conventions; external-checkpoint reproduction remains a separate gate."""

import re

import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def _scores(prediction, reference, *, data_range):
    mse = np.mean((prediction.astype(np.float64) - reference.astype(np.float64)) ** 2)
    psnr = (
        None
        if mse == 0
        else float(peak_signal_noise_ratio(reference, prediction, data_range=data_range))
    )
    return {
        "psnr_db": psnr,
        "ssim": float(
            structural_similarity(
                reference,
                prediction,
                channel_axis=-1,
                data_range=data_range,
                win_size=7,
                gaussian_weights=False,
                use_sample_covariance=True,
            )
        ),
    }


def gyroblur_metrics(prediction: torch.Tensor, reference: np.ndarray) -> dict:
    """GyroBlur-Synth convention: clip then truncate to uint8 RGB, no display gamma.

    Independent adapter of the published evaluation convention, using pinned skimage.
    This does not imply a released checkpoint has been reproduced within G5 tolerance.
    """
    if (
        reference.dtype != np.uint8
        or reference.ndim != 3
        or reference.shape[-1] != 3
        or tuple(prediction.shape) != (3, *reference.shape[:2])
        or not prediction.isfinite().all()
    ):
        raise ValueError(
            "finite C x H x W RGB prediction and matching uint8 H x W x 3 reference required"
        )
    converted = (
        (prediction.detach().cpu().clamp(0, 1) * 255).to(torch.uint8).permute(1, 2, 0).numpy()
    )
    return _scores(converted, reference, data_range=255)


def gyrodvd_metrics(prediction: np.ndarray, stored_reference: np.ndarray) -> dict:
    """Saved-byte convention: rotate GT clockwise, discard output alpha, float32/255.

    skimage 0.25.2 compatibility adapter; the pinned legacy 0.17.2 evaluator must still
    be reproduced in its isolated environment before an official benchmark claim.
    """
    if (
        prediction.dtype != np.uint8
        or stored_reference.dtype != np.uint8
        or prediction.ndim != 3
        or stored_reference.ndim != 3
        or prediction.shape[-1] not in (3, 4)
        or stored_reference.shape[-1] != 3
    ):
        raise ValueError("GyroDVD requires stored byte RGB reference and RGB/RGBA output")
    reference = np.rot90(stored_reference, -1).astype(np.float32) / 255
    prediction = prediction[..., :3].astype(np.float32) / 255
    return _scores(prediction, reference, data_range=1.0)


def gyrodvd_ids(sequences: dict[str, list[str]]) -> list[str]:
    """Freeze all 77 x 96 scored IDs; trim two frames at each temporal end."""
    if len(sequences) != 77:
        raise ValueError("official synthetic test requires 77 sequences")
    result = []
    for sequence, frames in sorted(sequences.items()):
        if len(frames) != 100 or len(set(frames)) != 100:
            raise ValueError("each sequence requires 100 unique frame IDs")
        ordered = sorted(
            frames, key=lambda s: [int(p) if p.isdigit() else p for p in re.split(r"(\d+)", s)]
        )
        result.extend(f"{sequence}/{frame}" for frame in ordered[2:-2])
    return result


def score_predictions(inputs: dict, references: dict, predictions: dict) -> list[dict]:
    """Score every expected GyroBlur RGB ID, with preregistered return-input failures.

    Inference happens outside this evaluator; reference arrays never reach a model.
    Extra outputs or unmatched input/reference IDs indicate a manifest error.
    """
    if not inputs or set(inputs) != set(references) or not set(predictions) <= set(inputs):
        raise ValueError("input, reference and prediction IDs do not match the frozen manifest")
    rows = []
    for key in sorted(inputs):
        failure = None
        prediction = predictions.get(key)
        if prediction is None:
            failure = "missing_output"
        elif prediction.shape != inputs[key].shape:
            failure = "shape_mismatch"
        elif not prediction.isfinite().all():
            failure = "nonfinite_output"
        output = inputs[key] if failure else prediction
        metrics = gyroblur_metrics(output, references[key])
        rows.append(
            {
                "id": key,
                "failure": failure,
                "used_input_fallback": failure is not None,
                "metrics": metrics,
            }
        )
    return rows
