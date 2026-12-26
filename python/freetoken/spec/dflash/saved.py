"""SavedContexts: a DFlash draft's context windows in host RAM, found again by token prefix.

The target's prefix cache restores the target's KV of a follow-up prompt, not the draft's context rows, and without them the draft would have to read the last ``window`` tokens' features from a fresh prefill. A context row depends on the tokens up to its position only, so a window saved with its tokens serves any later prompt over the part where the tokens agree.
Two moments are saved per request: the end of its prompt, which is where a follow-up diverges once the chat template drops the reasoning, and its last token.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass

import torch


@dataclass
class _Saved:
    tokens: torch.Tensor  # [n] cpu, the tokens whose last rows ``rows`` holds
    rows: torch.Tensor    # [R, H] cpu, position p at p % R


def common_prefix(a: torch.Tensor, b: torch.Tensor) -> int:
    n = min(a.numel(), b.numel())
    differ = (a[:n] != b[:n]).nonzero()
    return int(differ[0]) if differ.numel() else n


class SavedContexts:
    def __init__(self, window: int, capacity: int = 6) -> None:
        self.window, self.capacity = window, capacity
        self._entries: OrderedDict[int, _Saved] = OrderedDict()  # oldest first
        self._next = 0

    def save(self, tokens: torch.Tensor, rows: torch.Tensor) -> None:
        """The window ``rows`` ``[R, H]`` as it stands after ``tokens``."""
        for key, old in list(self._entries.items()):
            if torch.equal(old.tokens, tokens):
                del self._entries[key]
        while len(self._entries) >= self.capacity:
            self._entries.popitem(last=False)
        self._entries[self._next] = _Saved(tokens.clone(), rows.cpu())
        self._next += 1

    def load(self, tokens: torch.Tensor, out: torch.Tensor) -> int:
        """Fill the window ``out`` ``[R, H]`` for a prompt continuing after ``tokens``; positions nothing saved covers are zero. Returns how many were covered."""
        s, W = tokens.numel(), self.window
        best = (0, 0, None)
        for key, e in self._entries.items():
            lo = max(0, e.tokens.numel() - W + 1, s - W + 1)
            n = common_prefix(e.tokens, tokens) - lo
            if n > best[0]:
                best = (n, lo, key)
        out.zero_()
        n, lo, key = best
        if key is not None:
            self._entries.move_to_end(key)
            idx = torch.arange(lo, lo + n) % out.shape[0]
            out[idx.to(out.device)] = self._entries[key].rows[idx].to(out.device)
        return n


__all__ = ["SavedContexts", "common_prefix"]
