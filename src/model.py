"""Small, reproducible Transformer encoder for TPU precision benchmarks."""
from __future__ import annotations

from typing import Any

import jax.numpy as jnp
from flax import linen as nn


class EncoderBlock(nn.Module):
    d_model: int = 128
    num_heads: int = 4
    compute_dtype: Any = jnp.float32

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        residual = x
        y = nn.LayerNorm(dtype=self.compute_dtype, param_dtype=jnp.float32)(x)
        y = nn.MultiHeadDotProductAttention(
            num_heads=self.num_heads,
            qkv_features=self.d_model,
            out_features=self.d_model,
            dropout_rate=0.0,
            dtype=self.compute_dtype,
            param_dtype=jnp.float32,
        )(y, y)
        x = residual + y

        residual = x
        y = nn.LayerNorm(dtype=self.compute_dtype, param_dtype=jnp.float32)(x)
        y = nn.Dense(self.d_model * 4, dtype=self.compute_dtype, param_dtype=jnp.float32)(y)
        y = nn.gelu(y)
        y = nn.Dense(self.d_model, dtype=self.compute_dtype, param_dtype=jnp.float32)(y)
        return residual + y


class TinyTransformer(nn.Module):
    vocab_size: int = 128
    seq_len: int = 64
    d_model: int = 128
    num_heads: int = 4
    num_layers: int = 2
    compute_dtype: Any = jnp.float32

    @nn.compact
    def __call__(self, token_ids: jnp.ndarray) -> jnp.ndarray:
        x = nn.Embed(
            num_embeddings=self.vocab_size,
            features=self.d_model,
            dtype=self.compute_dtype,
            param_dtype=jnp.float32,
        )(token_ids)
        position_embedding = self.param(
            "position_embedding",
            nn.initializers.normal(stddev=0.02),
            (1, self.seq_len, self.d_model),
        )
        x = x + position_embedding.astype(self.compute_dtype)

        for layer_index in range(self.num_layers):
            x = EncoderBlock(
                d_model=self.d_model,
                num_heads=self.num_heads,
                compute_dtype=self.compute_dtype,
                name=f"encoder_{layer_index}",
            )(x)

        x = jnp.mean(x.astype(jnp.float32), axis=1)
        x = nn.LayerNorm(dtype=jnp.float32, param_dtype=jnp.float32)(x)
        return nn.Dense(2, dtype=jnp.float32, param_dtype=jnp.float32)(x)
