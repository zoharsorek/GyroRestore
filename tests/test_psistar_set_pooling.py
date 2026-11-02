"""The all-masked-row fix-up that keeps attention softmax finite."""

from __future__ import annotations

import torch

from gyrorestore._vendor.psistar.set_pooling import PMA, RecencyDecayBias, unmask_empty_rows


def _branching_reference(mask: torch.Tensor) -> torch.Tensor:
    """The clone-and-index form ``unmask_empty_rows`` replaced."""
    all_masked = mask.all(dim=1)
    if all_masked.any():
        mask = mask.clone()
        mask[all_masked] = False
    return mask


def test_matches_the_branching_form_it_replaced() -> None:
    torch.manual_seed(0)
    for _ in range(16):
        mask = torch.rand(6, 5) < 0.6
        mask[0] = True  # force the empty row the fix-up exists for
        assert torch.equal(unmask_empty_rows(mask), _branching_reference(mask))


def test_only_empty_rows_change() -> None:
    mask = torch.tensor([[True, True, True], [True, False, True], [False, False, False]])
    assert torch.equal(
        unmask_empty_rows(mask),
        torch.tensor([[False, False, False], [True, False, True], [False, False, False]]),
    )


def test_the_penalty_never_favours_an_older_position() -> None:
    bias = RecencyDecayBias(num_heads=4)(length=16, batch=2)
    assert bias.shape == (8, 1, 16)
    assert bool((bias[:, :, 1:] <= bias[:, :, :-1]).all())
    assert float(bias[:, :, 0].abs().max()) == 0.0


def test_the_heads_start_on_a_geometric_spread_of_rates() -> None:
    """One head reads about two positions and another most of them, before any training."""
    module = RecencyDecayBias(num_heads=4)
    rates = torch.nn.functional.softplus(module.raw_rate).detach()
    torch.testing.assert_close(rates, torch.tensor([0.5, 0.25, 0.125, 0.0625]))
    assert module.raw_rate.numel() == 4


def test_the_rate_stays_positive_however_it_is_trained() -> None:
    """A negative rate would make the pooling prefer the oldest slot, which is not the knob."""
    module = RecencyDecayBias(num_heads=2)
    with torch.no_grad():
        module.raw_rate.fill_(-40.0)
    assert bool((module(length=8, batch=1) <= 0).all())


def test_a_biased_pool_still_ignores_padded_tokens() -> None:
    """The bias arrives as a float mask, which is where a boolean padding mask gets dropped."""
    torch.manual_seed(0)
    pool = PMA(dim=16, num_heads=2, num_outputs=1, dropout=0.0).eval()
    tokens = torch.randn(2, 8, 16)
    padded = torch.zeros(2, 8, dtype=torch.bool)
    padded[:, 4:] = True
    junk = tokens.clone()
    junk[:, 4:] = 1e4
    bias = RecencyDecayBias(num_heads=2)(length=8, batch=2)
    with torch.no_grad():
        clean = pool(tokens, key_padding_mask=padded, attention_bias=bias)
        dirty = pool(junk, key_padding_mask=padded, attention_bias=bias)
    torch.testing.assert_close(clean, dirty)


def test_a_row_with_no_valid_token_stays_finite_under_a_bias() -> None:
    """Folding padding into the bias as -inf would leave an all-padded row's softmax undefined."""
    torch.manual_seed(0)
    pool = PMA(dim=16, num_heads=2, num_outputs=1, dropout=0.0).eval()
    bias = RecencyDecayBias(num_heads=2)(length=6, batch=2)
    with torch.no_grad():
        out = pool(
            torch.randn(2, 6, 16),
            key_padding_mask=torch.ones(2, 6, dtype=torch.bool),
            attention_bias=bias,
        )
    assert bool(out.isfinite().all())
