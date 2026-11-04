"""019 §35 (auditor): the streak estimator's sign and direction convention, pinned on a rendered
synthetic point light with a known OIS gain and timing offset."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
import s35_streaks as st  # noqa: E402
from test_kernel_set import geometry  # noqa: E402


def test_estimator_recovers_a_known_ois_gain_and_timing():
    """World motion = the true gyro; the recorded gyro = true read t_d late, divided by the OIS gain
    (hprime.model_rates' convention). The estimator must return ĝ = ois (not 1/ois) and τ̂ = t_d."""
    g = geometry()
    ois, td = 0.5, 5e-3
    times, frame = g.times.numpy(), g.frame.numpy()
    true = g.rates.numpy() * 3.0  # a streak of tens of px
    rec = np.stack([np.interp(times + td, times, true[:, a]) for a in range(3)], 1) / ois
    k = g.k.numpy()
    p = np.array([200.0, 150.0])
    world = st.neutral_geometry(times, true, frame, k)
    d, m = st.path(world, 0.0, p)
    blob = st.predicted_mask(st.render(d, m, 1.0, 1.5, 40), 160)
    rec_g = st.neutral_geometry(times, rec, frame, k)
    fit = st.fit_blob(blob, p, rec_g, 1.5)
    assert abs(fit["g"] - ois) <= 0.05, fit
    assert abs(fit["tau_ms"] - td * 1e3) <= 1.0 and fit["tau_identified"], fit
