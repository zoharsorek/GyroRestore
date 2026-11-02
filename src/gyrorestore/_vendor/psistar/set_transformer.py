"""Set Transformer components for variable-length input handling.

Based on "Set Transformer: A Framework for Attention-based Permutation-Invariant
Neural Networks" (Lee et al., 2019).

These components enable processing of variable numbers of sensors without
requiring a fixed input size. Key insight: use inducing points to reduce
the O(n^2) attention complexity to O(nm) where m << n.

Reference: https://arxiv.org/abs/1810.00825
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

# PMA now lives in the shared layer package; re-exported so existing importers keep working.
from gyrorestore._vendor.psistar.set_pooling import PMA as PMA
from gyrorestore._vendor.psistar.set_pooling import unmask_empty_rows


class MAB(nn.Module):
    """Multihead Attention Block.

    Basic building block that performs multihead attention between
    two sets of inputs: queries attend to key-values.

    MAB(X, Y) = LayerNorm(H + rFF(H))
    where H = LayerNorm(X + Multihead(X, Y, Y))

    Args:
        dim: Dimension of input/output embeddings
        num_heads: Number of attention heads
        dropout: Dropout probability
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by num_heads ({num_heads})")
        self.attn = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.ln1 = nn.LayerNorm(dim)
        self.ln2 = nn.LayerNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, 4 * dim),
            nn.GELU(),
            nn.Linear(4 * dim, dim),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        query: Tensor,
        key_value: Tensor,
        mask: Tensor | None = None,
    ) -> Tensor:
        """Apply multihead attention block.

        Args:
            query: Query tensor, shape (batch, n, dim)
            key_value: Key/value tensor, shape (batch, m, dim)
            mask: Optional key-padding mask over key_value, shape (batch, m); True ignores.

        Returns:
            Output tensor, shape (batch, n, dim)
        """
        if mask is not None:
            mask = unmask_empty_rows(mask)
        attn_out = self.attn(query, key_value, key_value, key_padding_mask=mask, need_weights=False)[0]
        h = self.ln1(query + attn_out)
        out: Tensor = self.ln2(h + self.ff(h))
        return out


class SAB(nn.Module):
    """Set Attention Block.

    Self-attention over a set: SAB(X) = MAB(X, X).
    Each element in the set attends to all other elements.

    Complexity: O(n^2) where n is the set size.

    Args:
        dim: Embedding dimension
        num_heads: Number of attention heads
        dropout: Dropout probability
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.mab = MAB(dim, num_heads, dropout)

    def forward(self, x: Tensor, mask: Tensor | None = None) -> Tensor:
        """Self-attention over the set.

        Args:
            x: Input set, shape (batch, n, dim)
            mask: Optional key-padding mask, shape (batch, n); True marks elements to ignore.

        Returns:
            Output set, shape (batch, n, dim)
        """
        return self.mab(x, x, mask)


class ISAB(nn.Module):
    """Induced Set Attention Block.

    Reduces O(n^2) attention to O(nm) using m inducing points.

    ISAB(X) = MAB(X, H) where H = MAB(I, X)
    - I: Learnable inducing points, shape (m, dim)
    - First MAB: Inducing points attend to input → compressed representation H
    - Second MAB: Input attends to compressed H → output

    This is the key component for handling large variable-size inputs efficiently.

    Args:
        dim: Embedding dimension
        num_heads: Number of attention heads
        num_inducing: Number of inducing points (m)
        dropout: Dropout probability
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 4,
        num_inducing: int = 32,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.inducing_points = nn.Parameter(torch.randn(1, num_inducing, dim))
        self.mab_i2x = MAB(dim, num_heads, dropout)
        self.mab_x2i = MAB(dim, num_heads, dropout)

    def forward(self, x: Tensor, mask: Tensor | None = None) -> Tensor:
        """Apply induced set attention.

        Args:
            x: Input set, shape (batch, n, dim)
            mask: Optional key-padding mask over x, shape (batch, n); True marks elements to ignore.

        Returns:
            Output set, shape (batch, n, dim)

        Note:
            The inducing points compress the input information into m vectors,
            then broadcast back to n output vectors. This reduces attention
            from O(n^2) to O(nm). Only the first MAB masks (x is the key set there);
            the second reads the always-valid inducing summary, so it needs no mask.
        """
        inducing = self.inducing_points.expand(x.shape[0], -1, -1)  # (batch, m, dim)
        h = self.mab_i2x(inducing, x, mask)  # (batch, m, dim)
        out: Tensor = self.mab_x2i(x, h)  # (batch, n, dim)
        return out


class SetTransformerEncoder(nn.Module):
    """Full Set Transformer encoder stack.

    Stacks multiple ISAB layers followed by PMA for pooling.
    Converts variable-size input set to fixed-size output.

    Architecture:
        Input (batch, n, dim)
        → ISAB × num_layers
        → PMA (pool to num_outputs)
        → Output (batch, num_outputs, dim)

    Args:
        dim: Embedding dimension
        num_heads: Attention heads per layer
        num_inducing: Inducing points per ISAB
        num_layers: Number of ISAB layers
        num_outputs: Number of output vectors from PMA
        dropout: Dropout probability
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 4,
        num_inducing: int = 32,
        num_layers: int = 2,
        num_outputs: int = 1,
        dropout: float = 0.1,
    ) -> None:
        raise NotImplementedError("Initialize: 1. nn.ModuleList of ISAB layers. 2. Final PMA layer for pooling.")

    def forward(self, x: Tensor, mask: Tensor | None = None) -> Tensor:
        """Encode variable-size set to fixed output.

        Args:
            x: Input set, shape (batch, n, dim)
            mask: Optional mask for valid elements

        Returns:
            Encoded output, shape (batch, num_outputs, dim)
        """
        raise NotImplementedError(
            "1. Pass through each ISAB layer sequentially. 2. Apply PMA for pooling. 3. Return pooled output."
        )
