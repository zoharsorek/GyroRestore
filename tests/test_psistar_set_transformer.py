"""Unit tests for the set_transformer blocks (MAB, SAB, ISAB) and the PMA pool."""

from __future__ import annotations

import pytest
import torch

from gyrorestore._vendor.psistar.set_transformer import ISAB, MAB, PMA, SAB

B, T, D = 3, 7, 32


class TestPMA:
    def test_output_shape_single_seed(self) -> None:
        pool = PMA(dim=D, num_heads=4, num_outputs=1)
        out = pool(torch.randn(B, T, D))
        assert out.shape == (B, 1, D)

    def test_output_shape_multi_seed(self) -> None:
        pool = PMA(dim=D, num_heads=4, num_outputs=3)
        out = pool(torch.randn(B, T, D))
        assert out.shape == (B, 3, D)

    def test_masked_tokens_do_not_affect_output(self) -> None:
        pool = PMA(dim=D, num_heads=4, dropout=0.0).eval()
        tokens = torch.randn(B, T, D)
        mask = torch.zeros(B, T, dtype=torch.bool)
        mask[:, T // 2 :] = True  # mark the tail as padding
        baseline = pool(tokens, mask)
        perturbed = tokens.clone()
        perturbed[:, T // 2 :] = torch.randn_like(perturbed[:, T // 2 :])  # only masked slots
        after = pool(perturbed, mask)
        torch.testing.assert_close(baseline, after)

    def test_fully_masked_row_is_finite(self) -> None:
        pool = PMA(dim=D, num_heads=4).eval()
        mask = torch.zeros(B, T, dtype=torch.bool)
        mask[0] = True  # one row has no valid token
        out = pool(torch.randn(B, T, D), mask)
        assert torch.isfinite(out).all()

    def test_gradient_flows_to_seed(self) -> None:
        pool = PMA(dim=D, num_heads=4)
        # pow(2) reduction avoids the LayerNorm zero-mean identity that makes a bare
        # feature-sum's gradient vanish to roundoff.
        pool(torch.randn(B, T, D)).pow(2).sum().backward()
        assert pool.seed.grad is not None and pool.seed.grad.abs().sum() > 0

    def test_num_heads_must_divide_dim(self) -> None:
        with pytest.raises(ValueError):
            PMA(dim=D, num_heads=5)


class TestMAB:
    def test_output_shape_follows_query(self) -> None:
        mab = MAB(D, num_heads=4)
        out = mab(torch.randn(B, 5, D), torch.randn(B, T, D))
        assert out.shape == (B, 5, D)

    def test_masked_keys_do_not_affect_output(self) -> None:
        mab = MAB(D, num_heads=4, dropout=0.0).eval()
        query, kv = torch.randn(B, 5, D), torch.randn(B, T, D)
        mask = torch.zeros(B, T, dtype=torch.bool)
        mask[:, T // 2 :] = True
        baseline = mab(query, kv, mask)
        kv2 = kv.clone()
        kv2[:, T // 2 :] = torch.randn_like(kv2[:, T // 2 :])  # perturb only masked keys
        torch.testing.assert_close(baseline, mab(query, kv2, mask))

    def test_fully_masked_row_is_finite(self) -> None:
        mab = MAB(D, num_heads=4).eval()
        mask = torch.zeros(B, T, dtype=torch.bool)
        mask[0] = True
        out = mab(torch.randn(B, 5, D), torch.randn(B, T, D), mask)
        assert torch.isfinite(out).all()

    def test_num_heads_must_divide_dim(self) -> None:
        with pytest.raises(ValueError):
            MAB(D, num_heads=5)


class TestSAB:
    def test_output_shape_preserved(self) -> None:
        out = SAB(D, num_heads=4)(torch.randn(B, T, D))
        assert out.shape == (B, T, D)


class TestISAB:
    def test_output_shape_preserves_set_size(self) -> None:
        out = ISAB(D, num_heads=4, num_inducing=5)(torch.randn(B, T, D))
        assert out.shape == (B, T, D)

    def test_masked_elements_do_not_affect_unmasked_output(self) -> None:
        isab = ISAB(D, num_heads=4, num_inducing=5, dropout=0.0).eval()
        x = torch.randn(B, T, D)
        mask = torch.zeros(B, T, dtype=torch.bool)
        mask[:, T // 2 :] = True
        baseline = isab(x, mask)
        x2 = x.clone()
        x2[:, T // 2 :] = torch.randn_like(x2[:, T // 2 :])  # perturb only masked elements
        torch.testing.assert_close(baseline[:, : T // 2], isab(x2, mask)[:, : T // 2])

    def test_fully_masked_row_is_finite(self) -> None:
        isab = ISAB(D, num_heads=4, num_inducing=5).eval()
        mask = torch.zeros(B, T, dtype=torch.bool)
        mask[0] = True
        out = isab(torch.randn(B, T, D), mask)
        assert torch.isfinite(out).all()

    def test_gradient_flows_to_inducing_points(self) -> None:
        isab = ISAB(D, num_heads=4, num_inducing=5)
        isab(torch.randn(B, T, D)).pow(2).sum().backward()
        assert isab.inducing_points.grad is not None and isab.inducing_points.grad.abs().sum() > 0
