"""019 §19b: A's DRUNet loads into the DPIR denoiser; the CG50 arm differs only in CG steps."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
import s_solver_check as s  # noqa: E402


@pytest.mark.skipif(not (s.A_WEIGHTS.exists() and s.DRUNET.exists()), reason="needs local weights")
def test_a_weights_in_dpir_and_cg50_arm():
    dru = s.a_drunet(torch.device("cpu"))
    state = torch.load(s.A_WEIGHTS, map_location="cpu")
    assert all(torch.equal(v, state["prior." + k]) for k, v in dru.state_dict().items())
    pre, cg10, cg50 = s.models(torch.device("cpu"))
    assert not torch.equal(pre.state_dict()["m_head.weight"], dru.state_dict()["m_head.weight"])
    assert (cg10.cg_steps, cg50.cg_steps) == (10, 50) and cg10.iterations == cg50.iterations == 8
