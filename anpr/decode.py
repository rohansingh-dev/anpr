"""CTC prefix beam search with Indian-plate format constraint.

Greedy argmax keeps 1 path; a single confused timestep (Q<->0, B<->8,
M<->N - exactly our measured top errors) ruins the read even when the
correct string sits at rank 2-5. Beam search keeps top-W prefixes by total
log-prob, then the format filter (STD/BH regex) picks the best LEGAL plate.
Pure knowledge, no retraining, ~ms on CPU for 40 timesteps.
"""
from __future__ import annotations
import math

import numpy as np


def _log_softmax(logits: np.ndarray) -> np.ndarray:
    m = logits.max(-1, keepdims=True)
    return logits - m - np.log(np.exp(logits - m).sum(-1, keepdims=True))


def ctc_prefix_beam(log_probs: np.ndarray, charset: str, blank: int = 0,
                    width: int = 12) -> list:
    """Hannun's CTC prefix beam search. Returns [(text, logprob)] sorted best-first."""
    # beams: prefix -> (logp_blank_ending, logp_nonblank_ending)
    beams = {"": (0.0, -1e30)}
    for t in range(log_probs.shape[0]):
        lp = log_probs[t]
        nxt: dict = {}
        for prefix, (pb, pnb) in beams.items():
            for c in range(len(charset) + 1):
                p = float(lp[c])
                if c == blank:
                    npb = _logaddexp(nxt.get(prefix, (-1e30, -1e30))[0], pb + p)
                    onb = nxt.get(prefix, (-1e30, -1e30))[1]
                    _merge(nxt, prefix, npb, onb)
                    continue
                ch = charset[c - 1]
                new_prefix = prefix if (prefix and prefix[-1] == ch) else prefix + ch
                if new_prefix == prefix:  # repeat without blank: extend non-blank
                    onb = _logaddexp(nxt.get(prefix, (-1e30, -1e30))[1], pnb + p)
                    _merge(nxt, prefix, nxt.get(prefix, (-1e30, -1e30))[0], onb)
                else:
                    tot = _logaddexp(pb, pnb) + p
                    cur = nxt.get(new_prefix, (-1e30, -1e30))
                    _merge(nxt, new_prefix, cur[0], _logaddexp(cur[1], tot))
        # also carry: non-blank ending extended by blank handled above; prune
        ranked = sorted(nxt.items(), key=lambda kv: _logaddexp(*kv[1]), reverse=True)[:width]
        beams = dict(ranked)
    out = [(pre, _logaddexp(pb, pnb)) for pre, (pb, pnb) in beams.items()]
    return sorted(out, key=lambda kv: kv[1], reverse=True)


def _logaddexp(a: float, b: float) -> float:
    if a == -1e30:
        return b
    if b == -1e30:
        return a
    m = max(a, b)
    return m + math.log1p(math.exp(-abs(a - b)))


def _merge(d: dict, k: str, pb: float, pnb: float):
    d[k] = (pb, pnb)


def beam_read(logits: np.ndarray, charset: str, is_valid, width: int = 12):
    """Best format-valid beam; falls back to best raw beam. Returns (text, conf)."""
    cands = ctc_prefix_beam(_log_softmax(logits.astype(np.float64)), charset, 0, width)
    if not cands:
        return "", 0.0
    for text, lp in cands:
        if text and is_valid(text):
            n = max(1, len(text))
            return text, round(float(min(1.0, math.exp(lp / max(1, len(text))))), 4)
    text, lp = cands[0]
    return text, round(float(min(1.0, math.exp(lp / max(1, len(text))))), 4) if text else ("", 0.0)
