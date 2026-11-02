"""Pool a token set to a fixed number of vectors by attention."""

from __future__ import annotations

from typing import cast

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def unmask_empty_rows(key_padding_mask: Tensor) -> Tensor:
    """Re-admit every key on rows that mask all of them, whose softmax would otherwise be NaN.

    Such a row holds no valid key, so what it attends to is arbitrary; only finiteness matters.
    """
    return key_padding_mask & ~key_padding_mask.all(dim=1, keepdim=True)


class PMA(nn.Module):
    """Pooling by Multihead Attention (Lee et al., 2019).

    Pools a variable-size token set to ``num_outputs`` vectors via learnable seed queries:
    ``PMA(X) = MAB(S, X)`` - the seeds attend over the set, then a residual feed-forward, both
    LayerNorm-ed. A key-padding mask excludes padded tokens; a row with no valid token falls
    back to attending over all tokens so the softmax stays finite.

    Unlike a mean or a max, the reduction is learned and content-addressed: the seed decides
    what to take from the set rather than the set's own extremes deciding for it.
    """

    def __init__(
        self,
        *,
        dim: int,
        num_heads: int = 4,
        num_outputs: int = 1,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by num_heads ({num_heads})")
        self.num_outputs = num_outputs
        self.seed = nn.Parameter(torch.randn(1, num_outputs, dim))
        self.attn = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.ln1 = nn.LayerNorm(dim)
        self.ln2 = nn.LayerNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: Tensor,
        key_padding_mask: Tensor | None = None,
        attention_bias: Tensor | None = None,
    ) -> Tensor:
        """Pool a token set ``(B, T, dim)`` to ``(B, num_outputs, dim)``.

        attention_bias: added to the scores, ``(B * num_heads, num_outputs, T)``, so it states
            a prior over positions that the content can still outweigh.
        """
        seed = self.seed.expand(x.shape[0], -1, -1)
        if key_padding_mask is not None:
            key_padding_mask = unmask_empty_rows(key_padding_mask)
        if attention_bias is not None and key_padding_mask is not None:
            # One additive mask: torch deprecates a float bias beside a boolean padding mask,
            # and unmask_empty_rows has already opened the rows that hold no valid key.
            blocked = key_padding_mask.repeat_interleave(self.attn.num_heads, dim=0).unsqueeze(1)
            attention_bias = attention_bias.masked_fill(blocked, float("-inf"))
            key_padding_mask = None
        attn_out = self.attn(
            seed,
            x,
            x,
            key_padding_mask=key_padding_mask,
            attn_mask=attention_bias,
            need_weights=False,
        )[0]
        h = self.ln1(seed + attn_out)
        return cast("Tensor", self.ln2(h + self.ff(h)))


class RecencyDecayBias(nn.Module):
    """A per-head score penalty that grows with a token's position, favouring the newest.

    Position 0 is the newest token, and head ``h`` penalises position ``j`` by
    ``softplus(raw_h) * j``, so the implied weighting decays geometrically with age and never
    inverts. The heads start on a geometric spread of rates, which gives one head a window of
    about two positions and another most of the sequence.

    A prior and not a constraint: the score it biases still carries the content term, so an
    older token that matters can outweigh the penalty.
    """

    def __init__(self, *, num_heads: int, num_outputs: int = 1) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.num_outputs = num_outputs
        rates = torch.tensor([0.5 ** (i + 1) for i in range(num_heads)])
        # softplus is what the forward applies, so the heads start on `rates`.
        self.raw_rate = nn.Parameter(rates.expm1().log())

    def forward(self, *, length: int, batch: int) -> Tensor:
        """The additive bias, ``(batch * num_heads, num_outputs, length)``."""
        age = torch.arange(length, device=self.raw_rate.device, dtype=self.raw_rate.dtype)
        penalty = -F.softplus(self.raw_rate).unsqueeze(-1) * age
        return (
            penalty.view(1, self.num_heads, 1, length)
            .expand(batch, self.num_heads, self.num_outputs, length)
            .reshape(batch * self.num_heads, self.num_outputs, length)
        )


__all__ = ["PMA", "RecencyDecayBias", "unmask_empty_rows"]
