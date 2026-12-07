"""A generation request and its serving state, shared by the scheduler and executor."""
from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field


@dataclass
class SamplingParams:
    max_tokens: int
    temperature: float = 1.0
    top_p: float = 1.0
    stop_token_ids: tuple[int, ...] = ()
    ignore_eos: bool = False


@dataclass(eq=False)  # identity equality: `r in running` must not compare fields
class Request:
    rid: int
    prompt_ids: list[int]
    params: SamplingParams
    arrival: float = field(default_factory=time.perf_counter)
    # Called from the engine thread with (token_id, finish_reason or None) for every new token,
    # and with (None, reason) when the request ends without a new token (abort, error).
    on_token: Callable[[int | None, str | None], None] | None = None

    num_prefilled: int = 0
    output_ids: list[int] = field(default_factory=list)
    token_times: list[float] = field(default_factory=list)
    blocks: list[int] = field(default_factory=list)
    finish_reason: str | None = None
    finish_time: float | None = None

    @property
    def prompt_len(self) -> int:
        return len(self.prompt_ids)

    @property
    def max_new_tokens(self) -> int:
        return self.params.max_tokens

    @property
    def footprint(self) -> int:
        """KV slots reserved on admission: the whole prompt plus every token it may generate."""
        return self.prompt_len + self.max_new_tokens

    @property
    def in_prefill(self) -> bool:
        return self.num_prefilled < self.prompt_len

    @property
    def remaining_prefill(self) -> int:
        return self.prompt_len - self.num_prefilled

    @property
    def context_len(self) -> int:
        """Tokens whose K/V are already in the cache (all but the newest generated token)."""
        return self.num_prefilled + max(0, len(self.output_ids) - 1)

    @property
    def finished(self) -> bool:
        return self.finish_reason is not None

    def ttft(self) -> float | None:
        return self.token_times[0] - self.arrival if self.token_times else None

    def tpot(self) -> float | None:
        """Mean time per output token after the first (the vLLM / DistServe definition)."""
        n = len(self.token_times)
        return (self.token_times[-1] - self.token_times[0]) / (n - 1) if n >= 2 else None
