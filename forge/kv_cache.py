"""Paged KV cache: fixed-size blocks of K/V per layer, handed out by the C++ allocator.

A sequence's context lives in a list of blocks (its block table) that need not be
contiguous, so memory is never fragmented and a finished request's blocks are reusable
at once. Each request reserves its full footprint (prompt + max_tokens) when admitted,
so a step can never run out of memory mid-flight and no preemption is needed.
"""
from __future__ import annotations

import torch

from ._ext import core


class PagedKVCache:
    def __init__(self, n_layers: int, n_kv_heads: int, head_dim: int, num_blocks: int, block_size: int,
                 dtype: torch.dtype = torch.float32, device: str = "cpu"):
        if num_blocks <= 0 or block_size <= 0:
            raise ValueError("num_blocks and block_size must be positive")
        self.block_size = block_size
        self.num_blocks = num_blocks
        self.alloc = core.BlockAllocator(num_blocks, block_size)
        shape = (num_blocks, block_size, n_kv_heads, head_dim)
        self.k = [torch.zeros(shape, dtype=dtype, device=device) for _ in range(n_layers)]
        self.v = [torch.zeros(shape, dtype=dtype, device=device) for _ in range(n_layers)]

    @classmethod
    def for_budget(cls, cfg, max_tokens: int, block_size: int, dtype, device) -> PagedKVCache:
        return cls(cfg.n_layers, cfg.n_kv_heads, cfg.head_dim, -(-max_tokens // block_size), block_size, dtype, device)

    @property
    def capacity_tokens(self) -> int:
        return self.num_blocks * self.block_size

    @property
    def num_free(self) -> int:
        return self.alloc.num_free

    @property
    def utilization(self) -> float:
        return self.alloc.utilization

    def blocks_needed(self, tokens: int) -> int:
        return self.alloc.blocks_needed(tokens)

    def allocate(self, tokens: int) -> list[int]:
        return self.alloc.admit(tokens)

    def free(self, blocks: list[int]) -> None:
        self.alloc.release(blocks)

    def slots(self, blocks: list[int], start: int, end: int) -> list[int]:
        """Physical slot (block * block_size + offset) of positions [start, end)."""
        return self.alloc.slots(blocks, start, end)
