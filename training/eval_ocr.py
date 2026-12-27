#!/usr/bin/env python
"""Evaluate plate-OCR ONNX models on labelled plate crops.

Model families (auto-detected per model, or forced with ``|type=...``):

``nrtr``   attention head, output ``[1, T, V]`` probabilities; charset file with
           ``blank, <unk>, <s>, </s>`` followed by the characters (one token per
           line); decoding stops at ``</s>``. (models/anpr_ocr_nrtr.onnx)
``ctc``    output ``[1, T, C]``, blank = 0, charset = dict file (one char per line)
           plus a space (PaddleOCR ``use_space_char``). Decoded like the runtime by
           default (``|decode=runtime``, port of anpr-core ``read_ctc``): greedy
           (collapse repeats, drop blanks); when that read is not a valid plate, a
           format-aware prefix beam search (width 12) over the same probabilities; when
           still invalid and the crop is tall (w/h < 2.4, h >= 30 px), the top and bottom
           halves are read separately and joined. ``|decode=greedy`` scores the plain
           greedy read. (models/anpr_ocr_ft.onnx with models/awiros/en_dict.txt)
``slots``  fixed-slot plate models, output ``[1, slots, vocab]`` with a pad symbol:

           * self-describing exports (``training/train_plate_ocr_lite.py``): ONNX
             metadata ``anpr_ocr_head=slots``, ``charset`` (symbols without the pad),
             ``pad_index`` and ``input``; the first pad ends the plate
             (``slot_decode=stop``). (models/plate_ocr_lite.onnx)
           * fast-plate-ocr models via their plate config YAML, or any model given
             ``|alphabet=...|pad=_``; pads are dropped wherever they occur
             (``slot_decode=skip``).

Type resolution order: ``|type=``, an alphabet (option or plate config) -> slots, a
charset sidecar (``<stem>_charset.txt`` / ``<stem>.charset.txt`` / ``<stem>_dict.txt``;
``</s>`` inside means nrtr), ONNX metadata (``anpr_ocr_head`` or ``type``), and
finally a CTC model whose class count matches ``models/awiros/en_dict.txt``.

Preprocessing is pluggable (``|pre=...`` plus per-field overrides):

``paddle``       default for nrtr/ctc; identical to ``anpr/ocr.py preprocess_crop``:
                 BGR, resize to height 48 keeping aspect (width = floor, max 320),
                 pad right with zeros, NCHW float32 /255.
``paddle-norm``  official PP-OCR recognisers: width = ceil, (x/255 - 0.5) / 0.5,
                 zero padding applied after normalisation.
``stretch``      plain resize to the model input, RGB, NCHW float32 /255. Self-describing
                 slot models also get ``interp=auto`` (AREA when shrinking, else
                 bilinear: train_plate_ocr_lite.py ``tile()``) and their ``input``
                 metadata (e.g. ``"RGB 0..1 NCHW 64x192 stretched"``).
``fastplate``    fast-plate-ocr: plain resize, RGB, NHWC uint8 (normalised in-graph).

Input size, layout (NCHW / NHWC) and dtype always follow a static input signature.

Metrics: exact match (normalised: A-Z0-9 only, upper case), exact match after
``format_correct`` (the runtime's digit-slot repair), character error rate,
valid-format rate (``anpr/postprocess.py`` rules after ``format_correct``, i.e. what
the runtime accepts as a valid plate), "valid but wrong" rate (reads that would
silently pass the format filter), accuracy / coverage at confidence thresholds
(``--conf-agg``: mean or weakest character probability), a runtime-style acceptance
gate (confidence >= t *and* valid format: share of crops accepted and precision of the
format-corrected text among them), buckets by plate length,
one-row vs two-row (crop h/w > ``--two-row-ratio``, default 0.45; meaningful for tight
crops only: dataset-2 renders are 520x280 and all count as two-row) and plate family,
top character confusions,
and CPU latency (batch 1, ``--threads``): per model pass, plus an interleaved
benchmark across models (``--bench-n``) that stays fair while other jobs load the CPU.

Latency caveat: ``models/anpr_ocr_ft.onnx`` (89%) and ``models/anpr_ocr_nrtr.onnx`` (58%)
store most weights as float32 *subnormals*; x86 CPUs then run them 22-56x slower
(1.5 s / 7.0 s per crop instead of 68 / 125 ms). Ship and evaluate copies cleaned with
``training/optimize_onnx.py`` (bit-identical outputs). ORT's flush-to-zero option
(``--ftz`` / ``|ftz=1``) is no substitute: ORT applies it to the calling thread once
per process, from the first session created, so it is effectively process-wide and a
model's latency then depends on which session was created first. Every model of a
run must therefore use the same FTZ setting (mixed settings are refused), and the
flag is only a measurement aid for unflushed files.

Model spec: ``PATH`` or ``PATH|key=value|...`` with keys ``type``, ``charset``,
``alphabet``, ``pad``, ``slot_decode`` (stop|skip), ``space`` (0/1), ``pre``,
``channels`` (bgr|rgb|gray), ``size`` (HxW), ``keep_aspect`` (0/1), ``layout``
(nchw|nhwc), ``dtype`` (float32|uint8), ``interp`` (linear|area|cubic|nearest|auto),
``plate_config`` (fast-plate-ocr YAML), ``decode`` (runtime|greedy; only CTC models
differ), ``ftz`` (0/1, same for every model), ``opt`` (ORT graph optimisation level for
this model: disable|basic|extended|all; anpr-core loads OCR models at basic), ``name``.
Overrides must agree with a static model input signature (checked at load).

Examples::

    # flush the subnormal weights once (identical outputs; sidecars are copied along)
    python training/optimize_onnx.py models/anpr_ocr_nrtr.onnx out/anpr_ocr_nrtr.onnx
    python training/optimize_onnx.py models/anpr_ocr_ft.onnx out/anpr_ocr_ft.onnx
    python training/eval_ocr.py --models out/anpr_ocr_nrtr.onnx out/anpr_ocr_ft.onnx \\
        models/plate_ocr_lite.onnx --labels "datasets/ocr_plates/labels.txt" --n 1000 \\
        --out-md eval/ocr.md --out-json eval/ocr.json

    # PaddleOCR list file ("path<TAB>label"), image paths relative to --images
    python training/eval_ocr.py --models models/anpr_ocr_nrtr.onnx \\
        --labels datasets/ocr_data/val_list.txt --images "datasets/ocr_plates/images"

    # a fast-plate-ocr model next to its plate config
    python training/eval_ocr.py --labels crops/labels.txt \\
        --models "cct_s.onnx|plate_config=cct_s_plate_config.yaml"
"""
from __future__ import annotations

import argparse
import datetime as _dt
import importlib.util
import json
import logging
import math
import os
import re
import sys
import time
from collections import Counter
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, NamedTuple, Sequence

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tooling_common import (  # noqa: E402
    INTERPOLATIONS, REPO_ROOT, ToolError, configure_logging, cpu_name, create_cpu_session,
    fmt, interleaved_latency, markdown_table, process_ftz, read_image, run_session,
    sample_items, session_metadata, session_runner, timing_stats, unique_names, write_json,
    write_text,
)

LOG = logging.getLogger("anpr.eval_ocr")

SCHEMA = "anpr.ocr-eval/v2"
#: Crops with height / width above this are counted as two-row plates.
TWO_ROW_RATIO = 0.45
#: Model families understood by the decoders.
OCR_TYPES = ("ctc", "nrtr", "slots")
#: Special tokens of attention (NRTR) charsets; never emitted as text.
NRTR_SPECIALS = frozenset({"blank", "<unk>", "<s>", "</s>", "<pad>", "<bos>", "<eos>"})
#: ONNX metadata keys naming the OCR head type (first present key wins).
META_HEAD_KEYS = ("anpr_ocr_head", "type")
#: Pad symbols tried, in order, for a slot charset taken from metadata.
SLOT_PAD_CANDIDATES = "_#~^|"
#: Default CTC dictionary of the Awiros / PaddleOCR models.
DEFAULT_CTC_DICT = REPO_ROOT / "models" / "awiros" / "en_dict.txt"
#: Confidence thresholds for the coverage / accuracy table.
CONF_THRESHOLDS = (0.3, 0.5, 0.7, 0.8, 0.9, 0.95)
#: Decoders selectable per model with ``|decode=`` (they differ for CTC models only).
DECODE_MODES = ("runtime", "greedy")
#: Prefix-beam width of the runtime's CTC fallback (anpr-core ``read_ctc``).
CTC_BEAM_WIDTH = 12
#: The runtime reads a crop as two halves when ``w / h`` is below this ...
SPLIT_MAX_ASPECT = 2.4
#: ... and the crop is at least this many pixels tall.
SPLIT_MIN_HEIGHT = 30.0
#: Sample used to smoke-test a plate rules module when it is loaded.
_RULES_SAMPLE = "KA01AB1234"


# --------------------------------------------------------------------------- #
# plate rules (the original anpr/postprocess.py, loaded without the package)
# --------------------------------------------------------------------------- #
@dataclass
class PlateRules:
    """Text normalisation + Indian format validation used for scoring.

    ``std`` / ``bharat`` (compiled patterns) and ``states`` only refine the plate-family
    buckets and are optional. Calls into the rules go through :meth:`norm`,
    :meth:`corrected` and :meth:`valid`, which report a failing rules function as
    :class:`ToolError` instead of a traceback.
    """

    normalise: Callable[[str], str]
    is_valid: Callable[[str], bool] | None
    format_correct: Callable[[str], Any] | None
    source: str
    std: Any = None
    bharat: Any = None
    states: frozenset[str] = frozenset()

    def _call(self, what: str, fn: Callable[[str], Any], text: str) -> Any:
        try:
            return fn(text)
        except Exception as exc:  # a custom rules module can fail in any way
            raise ToolError(f"plate rules {self.source}: {what}({text!r}) failed: "
                            f"{type(exc).__name__}: {exc}") from exc

    def norm(self, text: str) -> str:
        """Normalised text (``normalise``)."""
        return str(self._call("normalise", self.normalise, text))

    def corrected(self, text: str) -> str:
        """``format_correct`` text (the runtime's digit-slot repair); ``text`` without it."""
        if self.format_correct is None or not text:
            return text
        out = self._call("format_correct", self.format_correct, text)
        if isinstance(out, (tuple, list)):
            out = out[0] if out else text
        return str(out)

    def valid(self, text: str) -> bool | None:
        """``is_valid_indian_plate(text)`` (empty text is invalid); ``None`` without rules."""
        if self.is_valid is None:
            return None
        return bool(text) and bool(self._call("is_valid_indian_plate", self.is_valid, text))

    def plate_valid(self, text: str) -> bool:
        """The runtime's validity test (anpr-core ``plate_valid``): valid after
        ``format_correct``."""
        return bool(self.valid(self.corrected(text)))

    def family(self, text: str) -> str:
        """Coarse plate family of a normalised string."""
        if self.is_valid is None:
            return "unknown"
        if (self.std is not None and self.std.match(text)
                and (not self.states or text[:2] in self.states)):
            return "standard"
        if self.bharat is not None and self.bharat.match(text):
            return "bharat"
        return "other_valid" if self.valid(text) else "nonstandard"


def _basic_normalise(raw: str) -> str:
    return "".join(ch for ch in raw.strip().upper() if ch.isascii() and ch.isalnum())


def _rules_from_module(path: Path) -> PlateRules:
    """Execute a rules file as a standalone module and wrap it (see :func:`load_plate_rules`)."""
    if not path.is_file():
        raise FileNotFoundError(f"no such file: {path}")
    spec = importlib.util.spec_from_file_location("_anpr_postprocess", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"no loader for {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_anpr_postprocess"] = mod  # dataclasses / typing in the module need it
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        sys.modules.pop("_anpr_postprocess", None)
        raise
    missing = [n for n in ("normalise", "is_valid_indian_plate", "format_correct")
               if not callable(getattr(mod, n, None))]
    if missing:
        raise AttributeError(f"missing function(s) {missing}")

    def pattern(name: str) -> Any:
        v = getattr(mod, name, None)
        return v if callable(getattr(v, "match", None)) else None

    states = getattr(mod, "STATES", None)
    rules = PlateRules(mod.normalise, mod.is_valid_indian_plate, mod.format_correct, str(path),
                       pattern("STD"), pattern("BH"),
                       frozenset(str(s) for s in states)
                       if isinstance(states, (set, frozenset, list, tuple)) else frozenset())
    norm = rules.norm(_RULES_SAMPLE)  # smoke test: the functions run and return sane types
    rules.corrected(norm)
    rules.valid(norm)
    return rules


def load_plate_rules(path: Path | None = None) -> PlateRules:
    """Load the plate rules (default ``anpr/postprocess.py``) as a standalone module.

    The module must define ``normalise``, ``is_valid_indian_plate`` and
    ``format_correct``; ``STD`` / ``BH`` (compiled patterns) and ``STATES`` are optional
    and only refine the plate-family buckets.

    Raises:
        ToolError: an explicitly given module that cannot be loaded or fails its smoke
            test. The default module falls back to normalisation only, with a warning.
    """
    explicit = path is not None
    path = Path(path) if path is not None else REPO_ROOT / "anpr" / "postprocess.py"
    try:
        return _rules_from_module(path)
    except Exception as exc:  # executing a module can fail in any way
        if explicit:
            raise ToolError(f"cannot use plate rules {path}: {type(exc).__name__}: {exc}") from exc
        LOG.warning("plate rules unavailable (%s): valid-format metrics disabled", exc)
        return PlateRules(_basic_normalise, None, None, "builtin-normalise-only")


# --------------------------------------------------------------------------- #
# preprocessing
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Preprocess:
    """Pluggable crop preprocessing (input: BGR uint8 crop as read by OpenCV).

    ``interp="auto"`` uses AREA when the width shrinks and bilinear otherwise.
    """

    height: int = 48
    width: int = 320
    keep_aspect: bool = True
    width_round: str = "floor"
    channels: str = "bgr"
    layout: str = "nchw"
    dtype: str = "float32"
    scale: float = 1.0 / 255.0
    mean: float = 0.0
    std: float = 1.0
    pad_value: float = 0.0
    pad_after_norm: bool = False
    interp: str = "linear"

    def validate(self) -> None:
        """Raise ``ToolError`` on impossible settings."""
        if self.height < 1 or self.width < 1:
            raise ToolError(f"invalid OCR input size {self.height}x{self.width}")
        if self.channels not in ("bgr", "rgb", "gray"):
            raise ToolError(f"channels must be bgr|rgb|gray, got {self.channels!r}")
        if self.layout not in ("nchw", "nhwc"):
            raise ToolError(f"layout must be nchw|nhwc, got {self.layout!r}")
        if self.dtype not in ("float32", "uint8"):
            raise ToolError(f"dtype must be float32|uint8, got {self.dtype!r}")
        if self.width_round not in ("floor", "ceil"):
            raise ToolError("width_round must be floor|ceil")
        if self.interp != "auto" and self.interp not in INTERPOLATIONS:
            raise ToolError(f"unknown interpolation {self.interp!r}")
        if self.std == 0:
            raise ToolError("std must not be 0")

    def __call__(self, crop: np.ndarray) -> np.ndarray:
        """Crop (BGR or gray uint8) -> batch-1 model input."""
        img = crop
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        elif img.ndim == 3 and img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        if self.channels == "rgb":
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        elif self.channels == "gray":
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        ih, iw = img.shape[:2]
        h, w = self.height, self.width
        if self.keep_aspect:
            if self.width_round == "floor":
                nw = min(int(iw * (h / max(1, ih))), w)
            else:
                nw = min(int(math.ceil(h * iw / max(1, ih))), w)
            nw = max(1, nw)
        else:
            nw = w
        if self.interp == "auto":  # train_plate_ocr_lite.py tile(): AREA only when shrinking
            flag = cv2.INTER_AREA if iw > nw else cv2.INTER_LINEAR
        else:
            flag = INTERPOLATIONS[self.interp]
        resized = cv2.resize(img, (nw, h), interpolation=flag)
        if resized.ndim == 2:
            resized = resized[:, :, None]
        c = resized.shape[2]
        if self.dtype == "uint8":
            canvas = np.full((h, w, c), int(round(self.pad_value)), np.uint8)
            canvas[:, :nw] = resized
            x = canvas
        elif self.pad_after_norm:
            canvas = np.full((h, w, c), self.pad_value, np.float32)
            canvas[:, :nw] = (resized.astype(np.float32) * self.scale - self.mean) / self.std
            x = canvas
        else:
            canvas = np.full((h, w, c), self.pad_value, np.uint8 if float(
                self.pad_value).is_integer() and 0 <= self.pad_value <= 255 else np.float32)
            canvas[:, :nw] = resized
            x = canvas.astype(np.float32) * self.scale if self.scale != 1.0 / 255.0 else (
                canvas.astype(np.float32) / 255.0)
            if self.mean != 0.0 or self.std != 1.0:
                x = (x - self.mean) / self.std
        x = x.transpose(2, 0, 1) if self.layout == "nchw" else x
        return np.ascontiguousarray(x[None])


PRESETS: dict[str, Preprocess] = {
    "paddle": Preprocess(),
    "paddle-norm": Preprocess(width_round="ceil", mean=0.5, std=0.5, pad_after_norm=True),
    "stretch": Preprocess(keep_aspect=False, channels="rgb"),
    "fastplate": Preprocess(keep_aspect=False, channels="rgb", layout="nhwc", dtype="uint8",
                            pad_value=114.0),
}

_SIZE_RX = re.compile(r"^(\d+)x(\d+)$")


def apply_input_description(pp: Preprocess, desc: str) -> tuple[Preprocess, list[str]]:
    """Apply a free-text ``input`` metadata description such as
    ``"RGB 0..1 NCHW 64x192 stretched"`` to ``pp``.

    Understood tokens (any case): ``rgb`` / ``bgr`` / ``gray``, ``nchw`` / ``nhwc``,
    ``stretched`` / ``stretch`` (no aspect keeping), ``keep_aspect``, ``0..1``
    (x / 255), ``0..255`` (raw values), ``uint8`` / ``float32`` and ``HxW``.

    Returns:
        ``(preprocessing, tokens that were not understood)``.
    """
    changes: dict[str, Any] = {}
    ignored: list[str] = []
    for tok in re.split(r"[\s,;]+", desc.strip().lower()):
        if not tok:
            continue
        size = _SIZE_RX.match(tok)
        if tok in ("rgb", "bgr", "gray", "grey"):
            changes["channels"] = "gray" if tok == "grey" else tok
        elif tok in ("nchw", "nhwc"):
            changes["layout"] = tok
        elif tok in ("stretched", "stretch"):
            changes["keep_aspect"] = False
        elif tok in ("keep_aspect", "keep-aspect"):
            changes["keep_aspect"] = True
        elif tok == "0..1":
            changes.update(scale=1.0 / 255.0, mean=0.0, std=1.0)
        elif tok == "0..255":
            changes.update(scale=1.0, mean=0.0, std=1.0)
        elif tok in ("uint8", "float32"):
            changes["dtype"] = tok
        elif size:
            changes.update(height=int(size.group(1)), width=int(size.group(2)))
        else:
            ignored.append(tok)
    return replace(pp, **changes), ignored


# --------------------------------------------------------------------------- #
# decoding
# --------------------------------------------------------------------------- #
def as_probabilities(x: np.ndarray) -> np.ndarray:
    """Softmax over the last axis unless ``x`` already looks like probabilities."""
    x = np.asarray(x, np.float32)
    if x.size and (x.min() < -1e-4 or x.max() > 1.0 + 1e-4):
        e = np.exp(x - x.max(-1, keepdims=True))
        return e / e.sum(-1, keepdims=True)
    return x


def decode_ctc(probs: np.ndarray, charset: Sequence[str], blank: int = 0) -> tuple[str, list[float]]:
    """Greedy CTC: argmax, collapse repeats, drop blank; ``charset[i - 1]`` for id ``i``."""
    ids = probs.argmax(-1)
    top = probs.max(-1)
    out, conf, prev = [], [], -1
    for t, i in enumerate(ids):
        i = int(i)
        if i != prev and i != blank and 1 <= i <= len(charset):
            out.append(charset[i - 1])
            conf.append(float(top[t]))
        prev = i
    return "".join(out), conf


# --- runtime CTC decode: port of anpr-core ocr.rs (ctc_greedy / finish / beam_read) ---
_LOG_ZERO = -1e30


def normalise_ascii(text: str) -> str:
    """anpr-core ``normalise_ascii``: keep ASCII letters / digits, upper-cased."""
    return "".join(ch.upper() for ch in text if ch.isascii() and ch.isalnum())


def runtime_ctc_probs(out: np.ndarray) -> np.ndarray:
    """Per-step probabilities as anpr-core ``ctc_greedy`` computes them (float32).

    When any value of the whole ``[T, C]`` output lies outside ``[0, 1]`` (logits) every
    row is softmaxed, otherwise every row is divided by its sum.
    """
    x = np.array(out, dtype=np.float32)
    if x.ndim != 2:
        raise ValueError(f"expected a [T, C] output, got shape {x.shape}")
    if x.size == 0:
        return x
    seen = x[~np.isnan(x)]  # Rust's min / max skip NaN
    if seen.size and (float(seen.max()) > 1.0 or float(seen.min()) < 0.0):
        x = np.exp(x - x.max(-1, keepdims=True))
    return x / np.maximum(x.sum(-1, keepdims=True), np.float32(1e-12))


def ctc_greedy_runtime(probs: np.ndarray, tokens: Sequence[str]) -> tuple[str, list[float],
                                                                          list[float]]:
    """anpr-core ``ctc_greedy`` on :func:`runtime_ctc_probs` output.

    Per step the argmax id is emitted when it differs from the previous step's id, is
    not the blank (0) and lies within ``tokens`` (``tokens[id - 1]``).

    Returns:
        ``(raw text, top-1 probabilities, margins top-1 - top-2)`` of emitted tokens.
    """
    steps, vocab = probs.shape
    if steps == 0 or vocab == 0:
        return "", [], []
    clean = np.where(np.isnan(probs), np.float32(-np.inf), probs)  # Rust's max skips NaN
    ids = clean.argmax(-1)
    top1 = clean[np.arange(steps), ids]
    top2 = (np.partition(clean, vocab - 2, axis=-1)[:, vocab - 2] if vocab > 1
            else np.zeros(steps, np.float32))
    margin = top1 - np.maximum(top2, np.float32(0.0))
    out, cs, ms, prev = [], [], [], -1
    for t in range(steps):
        i = int(ids[t])
        if i != prev and i != 0 and i <= len(tokens):
            out.append(tokens[i - 1])
            cs.append(float(top1[t]))
            ms.append(float(margin[t]))
        prev = i
    return "".join(out), cs, ms


class RuntimeRead(NamedTuple):
    """Result of :func:`runtime_finish` (anpr-core ``OcrRead``)."""

    text: str               # normalise_ascii(raw)
    raw: str
    conf: float             # calibrated: mean * (0.5 + 0.5 * mean margin), <= 0.49 if invalid
    mean_char_prob: float
    min_char_prob: float
    path: str               # greedy | beam | split


def runtime_finish(raw: str, cs: Sequence[float], ms: Sequence[float],
                   plate_valid: Callable[[str], bool], path: str = "greedy") -> RuntimeRead:
    """anpr-core ``finish``: normalised text plus calibrated confidence."""
    text = normalise_ascii(raw)
    if not cs:
        return RuntimeRead(text, raw, 0.0, 0.0, 0.0, path)
    base = float(sum(cs) / len(cs))
    cert = float(sum(ms) / len(ms)) if ms else 1.0
    conf = base * (0.5 + 0.5 * min(1.0, max(0.0, cert)))
    if not plate_valid(text):
        conf = min(conf, 0.49)
    return RuntimeRead(text, raw, conf, base, float(min(cs)), path)


def _lse(a: float, b: float) -> float:
    if a <= _LOG_ZERO:
        return b
    if b <= _LOG_ZERO:
        return a
    return max(a, b) + math.log1p(math.exp(-abs(a - b)))


def ctc_beam_read(probs: np.ndarray, chars: Sequence[str], plate_valid: Callable[[str], bool],
                  width: int = CTC_BEAM_WIDTH) -> tuple[str, float] | None:
    """anpr-core ``beam_read``: CTC prefix beam search (Hannun et al.).

    ``chars[i]`` is the character of class ``i + 1`` (class 0 is the blank); scores are
    ``ln(p + 1e-12)`` in float64 and the ``width`` best prefixes survive each step.

    Returns:
        The best beam whose normalised text passes ``plate_valid``, else the best
        non-empty beam, with the per-character geometric-mean probability (capped at
        1); ``None`` when every beam is empty. Ties may be ordered differently from the
        runtime, whose beam map has no fixed order.
    """
    if width < 1:
        raise ValueError("width must be >= 1")
    steps, vocab = probs.shape
    n_cls = min(vocab, len(chars) + 1)
    if n_cls < 1:
        return None
    logp = np.log(probs[:, :n_cls].astype(np.float64) + 1e-12).tolist()
    beams: dict[str, tuple[float, float]] = {"": (0.0, _LOG_ZERO)}
    for t in range(steps):
        row = logp[t]
        nxt: dict[str, list[float]] = {}
        for prefix, (pb, pnb) in beams.items():
            total = _lse(pb, pnb)
            last = prefix[-1] if prefix else None
            e = nxt.setdefault(prefix, [_LOG_ZERO, _LOG_ZERO])
            e[0] = _lse(e[0], total + row[0])
            for c in range(1, n_cls):
                p = row[c]
                ch = chars[c - 1]
                if ch == last:  # a repeat without a blank collapses into the same prefix
                    e = nxt.setdefault(prefix, [_LOG_ZERO, _LOG_ZERO])
                    e[1] = _lse(e[1], pnb + p)
                    e2 = nxt.setdefault(prefix + ch, [_LOG_ZERO, _LOG_ZERO])
                    e2[1] = _lse(e2[1], pb + p)
                else:
                    e = nxt.setdefault(prefix + ch, [_LOG_ZERO, _LOG_ZERO])
                    e[1] = _lse(e[1], total + p)
        ranked = sorted(nxt.items(), key=lambda kv: _lse(kv[1][0], kv[1][1]), reverse=True)
        beams = {k: (v[0], v[1]) for k, v in ranked[:width]}
    final = sorted(((k, _lse(*v)) for k, v in beams.items()), key=lambda kv: kv[1], reverse=True)

    def conf(text: str, lp: float) -> float:
        return min(1.0, math.exp(lp / max(1, len(text))))

    for text, lp in final:
        if text and plate_valid(normalise_ascii(text)):
            return text, conf(text, lp)
    for text, lp in final:
        if text:
            return text, conf(text, lp)
    return None


def split_rows(height: int) -> tuple[int, int]:
    """Rows of the runtime's two-row split of a crop ``height`` pixels tall.

    anpr-core reads ``[y1, mid + ov]`` and ``[mid - ov, y2]`` with ``mid`` the middle
    and ``ov = max(h / 10, 4)``, at sub-pixel precision; here the bounds are rounded to
    whole rows. Returns ``(top_end, bottom_start)``: top = rows ``[0, top_end)``,
    bottom = rows ``[bottom_start, height)``.
    """
    mid, ov = height / 2.0, max(height / 10.0, 4.0)
    top_end = min(height, max(1, int(math.floor(mid + ov + 0.5))))
    bottom_start = max(0, min(height - 1, int(math.floor(mid - ov + 0.5))))
    return top_end, bottom_start


def decode_nrtr(probs: np.ndarray, tokens: Sequence[str]) -> tuple[str, list[float], int]:
    """Greedy attention decode: stop at ``</s>``, skip ids beyond the charset and
    special tokens. Returns ``(text, char_probs, specials_skipped)``."""
    ids = probs.argmax(-1)
    top = probs.max(-1)
    out, conf, specials = [], [], 0
    for i, p in zip(ids, top):
        i = int(i)
        if i >= len(tokens):
            continue
        tok = tokens[i]
        if tok == "</s>":
            break
        if tok in NRTR_SPECIALS:
            specials += 1
            continue
        out.append(tok)
        conf.append(float(p))
    return "".join(out).strip().upper(), conf, specials


def decode_slots(probs: np.ndarray, alphabet: str, pad: str,
                 stop_at_pad: bool = False) -> tuple[str, list[float]]:
    """Fixed-slot decode: argmax per slot. Pads end the plate (``stop_at_pad``, the
    train_plate_ocr_lite.py convention) or are dropped wherever they occur."""
    ids = probs.argmax(-1)
    top = probs.max(-1)
    out, conf = [], []
    for i, p in zip(ids, top):
        i = int(i)
        if i >= len(alphabet):
            continue
        ch = alphabet[i]
        if ch == pad:
            if stop_at_pad:
                break
            continue
        out.append(ch)
        conf.append(float(p))
    return "".join(out), conf


def slot_alphabet(charset: str, pad_index: int, pad: str = "") -> tuple[str, str]:
    """Slot alphabet from metadata: ``charset`` (symbols without the pad) with the pad
    symbol inserted at ``pad_index``.

    ``pad`` defaults to the first of :data:`SLOT_PAD_CANDIDATES` that the charset does
    not use. Returns ``(alphabet, pad)``.
    """
    if not 0 <= pad_index <= len(charset):
        raise ToolError(f"pad_index {pad_index} outside 0..{len(charset)}")
    if not pad:
        pad = next((c for c in SLOT_PAD_CANDIDATES if c not in charset), "")
        if not pad:
            raise ToolError("cannot choose a pad symbol; pass |pad=<char>")
    if len(pad) != 1 or pad in charset:
        raise ToolError(f"pad {pad!r} must be one character that is not in the charset")
    return charset[:pad_index] + pad + charset[pad_index:], pad


def edit_distance(a: str, b: str) -> int:
    """Levenshtein distance."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


# --------------------------------------------------------------------------- #
# models
# --------------------------------------------------------------------------- #
_OPT_LEVELS = ("disable", "basic", "extended", "all")
_SPEC_KEYS = frozenset({"type", "charset", "alphabet", "pad", "slot_decode", "space", "pre",
                        "channels", "size", "keep_aspect", "layout", "dtype", "plate_config",
                        "name", "interp", "ftz", "opt", "decode"})
#: Model input element types the preprocessing can produce.
_INPUT_TYPES = {"tensor(float)": "float32", "tensor(uint8)": "uint8"}


def parse_model_spec(spec: str) -> tuple[Path, dict[str, str]]:
    """``PATH|key=value|...`` -> (path, options)."""
    parts = spec.split("|")
    opts: dict[str, str] = {}
    for p in parts[1:]:
        if not p.strip():
            continue
        if "=" not in p:
            raise ToolError(f"bad model option {p!r} in {spec!r} (expected key=value)")
        k, v = p.split("=", 1)
        opts[k.strip().lower()] = v.strip()
    unknown = sorted(set(opts) - _SPEC_KEYS)
    if unknown:
        raise ToolError(f"unknown model option(s) {unknown} in {spec!r}")
    return Path(parts[0].strip().strip('"')), opts


def _read_tokens(path: Path) -> list[str]:
    """One token per line. Lines split on ``\\n`` only and lose trailing ``\\r`` (like
    Rust's ``str::lines``), so CRLF files work and a ``" "`` (space) token survives."""
    try:
        text = path.read_bytes().decode("utf-8-sig")  # no universal-newline translation
    except (OSError, UnicodeDecodeError) as exc:
        raise ToolError(f"cannot read charset {path}: {exc}") from exc
    lines = [line.rstrip("\r") for line in text.split("\n")]
    if lines and lines[-1] == "":
        lines.pop()  # newline at end of file
    return lines


def _flag(v: str) -> bool:
    return v.strip().lower() in ("1", "true", "yes", "y", "on")


class OcrRead(NamedTuple):
    """One decoded crop plus its timings (summed over every inference of the crop).

    For a read taken from the runtime CTC beam, ``conf`` and ``min_conf`` are both the
    beam's per-character geometric-mean probability (as anpr-core reports it).
    """

    text: str
    conf: float      # mean probability of the emitted characters (0 when empty)
    min_conf: float  # weakest emitted character probability (0 when empty)
    specials: int    # NRTR special tokens skipped
    pre_ms: float
    infer_ms: float
    post_ms: float
    path: str = "greedy"  # decode that produced the text: greedy | beam | split


@dataclass
class OcrModel:
    """A loaded OCR model with its decoder and preprocessing.

    CTC models with ``decode == "runtime"`` and a ``plate_valid`` function are decoded
    like anpr-core ``read_ctc`` (greedy, then format-aware beam, then two-row split);
    every other model is decoded greedily (the runtime's NRTR / slot decode).
    """

    path: Path
    name: str
    kind: str
    session: Any
    input_name: str
    output_index: int
    preprocess: Preprocess
    charset: list[str] = field(default_factory=list)
    alphabet: str = ""
    pad: str = "_"
    slot_stop: bool = False
    notes: list[str] = field(default_factory=list)
    load_ms: float = 0.0  # session creation (graph optimisation included)
    decode: str = "greedy"
    plate_valid: Callable[[str], bool] | None = None

    def infer(self, x: np.ndarray) -> np.ndarray:
        """Model output for one preprocessed input, batch dimension removed."""
        out = run_session(self.session, {self.input_name: x}, self.name)[self.output_index]
        return np.asarray(out)[0]

    def read(self, crop: np.ndarray) -> OcrRead:
        """Preprocess, run and decode one crop."""
        t0 = time.perf_counter()
        x = self.preprocess(crop)
        t1 = time.perf_counter()
        out = self.infer(x)
        t2 = time.perf_counter()
        if self.kind == "ctc" and self.decode == "runtime" and self.plate_valid is not None:
            return self._read_ctc_runtime(crop, out, self.plate_valid, (t1 - t0) * 1e3,
                                          (t2 - t1) * 1e3)
        probs = as_probabilities(out)
        specials = 0
        if self.kind == "ctc":
            text, cs = decode_ctc(probs, self.charset)
        elif self.kind == "nrtr":
            text, cs, specials = decode_nrtr(probs, self.charset)
        else:
            text, cs = decode_slots(probs, self.alphabet, self.pad, self.slot_stop)
        conf = float(np.mean(cs)) if cs else 0.0
        low = float(min(cs)) if cs else 0.0
        t3 = time.perf_counter()
        return OcrRead(text, conf, low, specials, (t1 - t0) * 1e3, (t2 - t1) * 1e3,
                       (t3 - t2) * 1e3)

    def _read_ctc_runtime(self, crop: np.ndarray, out: np.ndarray,
                          valid: Callable[[str], bool], pre_ms: float,
                          infer_ms: float) -> OcrRead:
        """anpr-core ``read_ctc`` on a crop whose first inference output is ``out``."""
        t0 = time.perf_counter()
        probs = runtime_ctc_probs(out)
        best = runtime_finish(*ctc_greedy_runtime(probs, self.charset), valid, "greedy")
        if not valid(best.text):  # level 2: format-aware prefix beam over the same output
            chars = [tok[0] if tok else " " for tok in self.charset]
            beam = ctc_beam_read(probs, chars, valid, CTC_BEAM_WIDTH)
            if beam is not None:
                bt, bc = beam
                bn = normalise_ascii(bt)
                ok = valid(bn)
                if ok or bc > best.conf:
                    best = RuntimeRead(bn, bt, bc if ok else min(bc, 0.49), bc, bc, "beam")
        post_ms = (time.perf_counter() - t0) * 1e3
        h, w = crop.shape[:2]
        if not valid(best.text) and w / max(h, 1) < SPLIT_MAX_ASPECT and h >= SPLIT_MIN_HEIGHT:
            top_end, bottom_start = split_rows(h)  # level 3: read the two rows separately
            halves = []
            for band in (crop[:top_end], crop[bottom_start:]):
                a = time.perf_counter()
                xb = self.preprocess(band)
                b = time.perf_counter()
                ob = self.infer(xb)
                c = time.perf_counter()
                halves.append(ctc_greedy_runtime(runtime_ctc_probs(ob), self.charset))
                pre_ms += (b - a) * 1e3
                infer_ms += (c - b) * 1e3
                post_ms += (time.perf_counter() - c) * 1e3
            t = time.perf_counter()
            (t1, c1, m1), (t2, c2, m2) = halves
            if t1 and t2 and t1[-1] == t2[0]:
                t2 = t2[1:]
            combo = t1 + t2
            cn = normalise_ascii(combo)
            if valid(cn) or (cn and not best.text):
                best = runtime_finish(combo, c1 + c2, m1 + m2, valid, "split")
            post_ms += (time.perf_counter() - t) * 1e3
        return OcrRead(best.text, best.mean_char_prob, best.min_char_prob, 0, pre_ms, infer_ms,
                       post_ms, best.path)


def _load_plate_config(path: Path) -> dict[str, Any]:
    try:
        import yaml
    except ImportError as exc:
        raise ToolError(f"reading plate config {path} needs PyYAML: {exc}") from exc
    try:
        cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as exc:
        raise ToolError(f"cannot read plate config {path}: {exc}") from exc
    if not isinstance(cfg, dict) or "alphabet" not in cfg:
        raise ToolError(f"{path} is not a fast-plate-ocr plate config (no 'alphabet')")
    return cfg


def check_input_signature(pp: Preprocess, shape: Sequence[Any], input_type: str,
                          label: str) -> None:
    """Raise ``ToolError`` when ``pp`` cannot feed a model input of ``shape`` /
    ``input_type`` (static dimensions only; symbolic ones accept any size)."""
    def static(d: Any) -> bool:
        return isinstance(d, int) and d > 0

    problems: list[str] = []
    if input_type not in _INPUT_TYPES:
        problems.append(f"unsupported input type {input_type} (float32 or uint8 only)")
    elif _INPUT_TYPES[input_type] != pp.dtype:
        problems.append(f"dtype {pp.dtype} but the input is {_INPUT_TYPES[input_type]}")
    if static(shape[0]) and shape[0] != 1:
        problems.append(f"batch {shape[0]} (the evaluation runs batch 1)")
    sig = ("nchw" if static(shape[1]) and shape[1] in (1, 3) else
           "nhwc" if static(shape[3]) and shape[3] in (1, 3) else None)
    if sig is not None and sig != pp.layout:
        problems.append(f"layout {pp.layout} but the input is {sig}")
    else:
        h_i, w_i, c_i = (1, 2, 3) if pp.layout == "nhwc" else (2, 3, 1)
        if static(shape[h_i]) and shape[h_i] != pp.height:
            problems.append(f"height {pp.height} but the input has {shape[h_i]}")
        if static(shape[w_i]) and shape[w_i] != pp.width:
            problems.append(f"width {pp.width} but the input has {shape[w_i]}")
        channels = 1 if pp.channels == "gray" else 3
        if static(shape[c_i]) and shape[c_i] != channels:
            problems.append(f"channels {pp.channels} ({channels}) but the input has "
                            f"{shape[c_i]}")
    if problems:
        raise ToolError(f"{label}: preprocessing does not fit the model input "
                        f"{list(shape)} {input_type}: " + "; ".join(problems))


def resolve_ftz(specs: Sequence[str], default: bool = False) -> bool:
    """The single flush-to-zero setting of a run (``|ftz=`` options, else ``default``).

    ONNX Runtime applies ``session.set_denormal_as_zero`` to the calling thread once per
    process, from the first session created (see :func:`tooling_common.process_ftz`),
    so models with different settings in one process would get latencies that depend
    on their order.

    Raises:
        ToolError: the models ask for different settings.
    """
    wanted = []
    for spec in specs:
        path, opts = parse_model_spec(spec)
        wanted.append((path.name, _flag(opts["ftz"]) if "ftz" in opts else bool(default)))
    if len({v for _, v in wanted}) > 1:
        on = [n for n, v in wanted if v]
        off = [n for n, v in wanted if not v]
        raise ToolError(
            f"mixed flush-to-zero settings (on: {on}; off: {off}). ONNX Runtime applies "
            "set_denormal_as_zero to the calling thread once per process (first session "
            "wins), so latencies would depend on model order. Evaluate them in separate "
            "runs, or better flush the weights with training/optimize_onnx.py and drop "
            "--ftz / |ftz=")
    return wanted[0][1] if wanted else bool(default)


def load_ocr_model(spec: str, threads: int, opt_level: str,
                   denormal_as_zero: bool = False, decode: str = "runtime",
                   plate_valid: Callable[[str], bool] | None = None) -> OcrModel:
    """Load a model and resolve type, charset and preprocessing (auto or from options).

    Args:
        spec: ``PATH`` or ``PATH|key=value|...`` (see the module docstring).
        threads: ORT intra-op threads.
        opt_level: ORT graph optimisation level.
        denormal_as_zero: ORT flush-to-zero default (a ``|ftz=`` option overrides it;
            see :func:`resolve_ftz` for why one run should not mix settings).
        decode: CTC decode, ``runtime`` | ``greedy`` (a ``|decode=`` option overrides it).
        plate_valid: the runtime's validity test (:meth:`PlateRules.plate_valid`); the
            runtime CTC decode needs it and falls back to greedy without it.
        A ``|opt=`` option overrides ``opt_level`` the same way.

    Raises:
        ToolError: unreadable model, unknown type, charset / output size mismatch,
            options that do not fit a static input signature.
    """
    path, opts = parse_model_spec(spec)
    ftz = _flag(opts["ftz"]) if "ftz" in opts else denormal_as_zero
    level = opts.get("opt", opt_level).lower()
    if level not in _OPT_LEVELS:
        raise ToolError(f"opt must be one of {_OPT_LEVELS}, got {level!r}")
    decode = opts.get("decode", decode).lower()
    if decode not in DECODE_MODES:
        raise ToolError(f"decode must be one of {DECODE_MODES}, got {decode!r}")
    prior_ftz = process_ftz()
    t_load = time.perf_counter()
    sess = create_cpu_session(path, threads, level, ftz)
    load_ms = (time.perf_counter() - t_load) * 1e3
    meta = session_metadata(sess)
    meta_head = next((str(meta[k]).strip().lower() for k in META_HEAD_KEYS if meta.get(k)), "")
    meta_charset = str(meta.get("charset", "") or "")
    inp = sess.get_inputs()[0]
    ishape = list(inp.shape)
    if len(ishape) != 4:
        raise ToolError(f"{path.name}: expected a 4-D image input, got {ishape}")
    in_uint8 = "uint8" in inp.type
    nchw = isinstance(ishape[1], int) and ishape[1] in (1, 3)
    nhwc = isinstance(ishape[3], int) and ishape[3] in (1, 3) and not nchw
    outs = sess.get_outputs()
    out_idx = 0
    for i, o in enumerate(outs):
        if "plate" in o.name.lower():
            out_idx = i
            break
    oshape = list(outs[out_idx].shape)
    if len(oshape) != 3:
        raise ToolError(f"{path.name}: expected a [1, T, V] output, got {oshape}")
    vocab = oshape[2] if isinstance(oshape[2], int) else None
    notes: list[str] = ["ORT flush-to-zero"] if ftz else []
    if prior_ftz is not None and prior_ftz != ftz:
        notes.append(f"WARNING: this process already fixed ORT flush-to-zero={prior_ftz} for "
                     f"its calling thread; latency does not represent ftz={ftz}")
    if level != opt_level:
        notes.append(f"ORT opt level {level}")

    plate_cfg: dict[str, Any] = {}
    pc_path = Path(opts["plate_config"]) if "plate_config" in opts else None
    if pc_path is None:
        for cand in (path.with_name(f"{path.stem}_plate_config.yaml"), path.with_suffix(".yaml")):
            if cand.is_file():
                pc_path = cand
                break
    if pc_path is not None:
        plate_cfg = _load_plate_config(pc_path)
        notes.append(f"plate config {pc_path.name}")

    kind = opts.get("type", "").lower()
    alphabet = opts.get("alphabet", str(plate_cfg.get("alphabet", "")))
    pad_opt = opts.get("pad", str(plate_cfg["pad_char"]) if "pad_char" in plate_cfg else "")
    charset_path = Path(opts["charset"]) if "charset" in opts else None
    if charset_path is None and not kind and not alphabet:
        for cand in (path.with_name(f"{path.stem}_charset.txt"),
                     path.with_name(f"{path.stem}.charset.txt"),
                     path.with_name(f"{path.stem}_dict.txt")):
            if cand.is_file():
                charset_path = cand
                break
    if not kind:
        if alphabet:
            kind = "slots"
        elif charset_path is not None:
            kind = "nrtr" if "</s>" in _read_tokens(charset_path) else "ctc"
        elif meta_head in OCR_TYPES:
            kind = meta_head
            notes.append(f"type {kind} from metadata")
        elif DEFAULT_CTC_DICT.is_file() and vocab is not None and vocab in (
                len([t for t in _read_tokens(DEFAULT_CTC_DICT) if t]) + 1,
                len([t for t in _read_tokens(DEFAULT_CTC_DICT) if t]) + 2):
            kind, charset_path = "ctc", DEFAULT_CTC_DICT
            notes.append(f"auto: CTC with {DEFAULT_CTC_DICT.name} (vocab {vocab})")
        else:
            raise ToolError(f"{path.name}: cannot infer the OCR type; pass "
                            f"'{path}|type=ctc|charset=dict.txt' (or nrtr / slots)")
    if kind not in OCR_TYPES:
        raise ToolError(f"{path.name}: unknown type {kind!r}")

    charset: list[str] = []
    pad = pad_opt or "_"
    slot_stop = False
    slots_from_meta = False
    if kind == "ctc":
        if charset_path is None and meta_charset:
            charset = list(meta_charset)
            if _flag(opts.get("space", "0")) and " " not in charset:
                charset.append(" ")
            notes.append("charset from metadata")
        else:
            charset_path = charset_path or (DEFAULT_CTC_DICT if DEFAULT_CTC_DICT.is_file() else None)
            if charset_path is None:
                raise ToolError(f"{path.name}: CTC model needs |charset=dict.txt")
            charset = [t for t in _read_tokens(charset_path) if t != ""]
            if _flag(opts.get("space", "1")) and " " not in charset:
                charset.append(" ")
        if vocab is not None and vocab != len(charset) + 1:
            src = charset_path.name if charset_path is not None else "metadata"
            raise ToolError(f"{path.name}: charset {src} has {len(charset)} symbols "
                            f"+ blank but the model outputs {vocab} classes")
    elif kind == "nrtr":
        if charset_path is None:
            raise ToolError(f"{path.name}: NRTR model needs |charset=tokens.txt")
        charset = _read_tokens(charset_path)
        while charset and charset[-1] == "" and len(charset) > 1:
            charset.pop()  # trailing newline artefacts (a lone " " line is kept)
        if "</s>" not in charset:
            raise ToolError(f"{charset_path} has no </s> token; is this an NRTR charset?")
        if vocab is not None and vocab not in (len(charset), len(charset) + 1):
            notes.append(f"WARNING: {len(charset)} tokens vs {vocab} outputs")
    else:
        if not alphabet and meta_charset:
            try:
                pad_index = int(str(meta.get("pad_index", "0")).strip())
            except ValueError as exc:
                raise ToolError(f"{path.name}: bad pad_index metadata "
                                f"{meta.get('pad_index')!r}") from exc
            alphabet, pad = slot_alphabet(meta_charset, pad_index, pad_opt)
            slots_from_meta = True
            notes.append(f"slots from metadata (pad index {pad_index})")
        if not alphabet:
            raise ToolError(f"{path.name}: slot model needs |alphabet=... or |plate_config=... "
                            f"(or charset / pad_index metadata)")
        if vocab is not None and vocab != len(alphabet):
            raise ToolError(f"{path.name}: alphabet has {len(alphabet)} symbols, "
                            f"model outputs {vocab}")
        if len(pad) != 1:
            raise ToolError("pad must be a single character")
        mode = opts.get("slot_decode", "stop" if slots_from_meta else "skip").lower()
        if mode not in ("stop", "skip"):
            raise ToolError(f"slot_decode must be stop|skip, got {mode!r}")
        slot_stop = mode == "stop"
        notes.append(f"slot decode {mode}")
    if charset_path is not None:
        notes.append(f"charset {charset_path}")

    preset = opts.get("pre") or ("fastplate" if (kind == "slots" and (in_uint8 or nhwc))
                                 else "stretch" if kind == "slots" else "paddle")
    if preset not in PRESETS:
        raise ToolError(f"unknown preprocessing preset {preset!r} ({sorted(PRESETS)})")
    pp = PRESETS[preset]
    if "pre" not in opts:
        if slots_from_meta:
            pp = replace(pp, interp="auto")
        desc = str(meta.get("input", "") or "")
        if desc:
            pp, ignored = apply_input_description(pp, desc)
            notes.append(f"input metadata {desc!r}" + (f" (ignored {ignored})" if ignored else ""))
    layout = "nhwc" if nhwc else "nchw" if nchw else pp.layout  # a static signature wins
    h_idx, w_idx = (1, 2) if layout == "nhwc" else (2, 3)
    h = ishape[h_idx] if isinstance(ishape[h_idx], int) else pp.height
    w = ishape[w_idx] if isinstance(ishape[w_idx], int) else pp.width
    pp = replace(pp, height=int(h), width=int(w), layout=layout,
                 dtype="uint8" if in_uint8 else "float32")
    if plate_cfg:
        mode = str(plate_cfg.get("image_color_mode", "rgb")).lower()
        pc = plate_cfg.get("padding_color", 114)
        try:
            pp = replace(pp, height=int(plate_cfg.get("img_height", pp.height)),
                         width=int(plate_cfg.get("img_width", pp.width)),
                         keep_aspect=bool(plate_cfg.get("keep_aspect_ratio", False)),
                         channels="gray" if mode.startswith("gray") else "rgb",
                         interp=str(plate_cfg.get("interpolation", "linear")).lower(),
                         pad_value=float(pc[0] if isinstance(pc, (list, tuple)) and pc else pc))
        except (TypeError, ValueError) as exc:
            raise ToolError(f"{path.name}: bad value in plate config {pc_path}: {exc}") from exc
    overrides: dict[str, Any] = {}
    if "channels" in opts:
        overrides["channels"] = opts["channels"].lower()
    if "layout" in opts:
        overrides["layout"] = opts["layout"].lower()
    if "dtype" in opts:
        overrides["dtype"] = opts["dtype"].lower()
    if "keep_aspect" in opts:
        overrides["keep_aspect"] = _flag(opts["keep_aspect"])
    if "interp" in opts:
        overrides["interp"] = opts["interp"].lower()
    if "size" in opts:
        try:
            hh, ww = (int(v) for v in opts["size"].lower().split("x"))
        except ValueError as exc:
            raise ToolError(f"size must look like 48x320, got {opts['size']!r}") from exc
        overrides.update(height=hh, width=ww)
    pp = replace(pp, **overrides)
    pp.validate()
    check_input_signature(pp, ishape, inp.type, path.name)
    if kind != "ctc":
        decode = "greedy"  # the runtime's NRTR / slot decode is the greedy one
    elif decode == "runtime" and plate_valid is None:
        decode = "greedy"
        notes.append("decode greedy: the runtime CTC fallbacks need the plate rules")
    else:
        notes.append(f"decode {decode}")
    name = opts.get("name") or path.stem
    return OcrModel(path, name, kind, sess, inp.name, out_idx, pp, charset, alphabet, pad,
                    slot_stop, notes + [f"preprocess {preset}: {pp.height}x{pp.width} "
                                        f"{pp.channels} {pp.layout} {pp.dtype} "
                                        f"keep_aspect={pp.keep_aspect} interp={pp.interp}"],
                    round(load_ms, 1), decode, plate_valid)


def load_models(specs: Sequence[str], threads: int, opt_level: str,
                denormal_as_zero: bool = False, decode: str = "runtime",
                plate_valid: Callable[[str], bool] | None = None) -> list[OcrModel]:
    """Load every model up front (a bad spec fails before any evaluation work starts)
    and make the model names unique.

    Raises:
        ToolError: a bad spec, or models asking for different flush-to-zero settings
            (:func:`resolve_ftz`).
    """
    ftz = resolve_ftz(specs, denormal_as_zero)
    models = [load_ocr_model(s, threads, opt_level, ftz, decode, plate_valid) for s in specs]
    for m, name in zip(models, unique_names([m.name for m in models])):
        m.name = name
    return models


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
@dataclass
class Crop:
    """A labelled plate crop (``width``/``height`` filled once it has been decoded)."""

    path: Path
    label: str
    raw_label: str
    width: int = 0
    height: int = 0
    two_row_ratio: float = TWO_ROW_RATIO

    @property
    def two_row(self) -> bool:
        """Tall crops (h/w above ``two_row_ratio``) are two-row plates."""
        return self.height / max(1, self.width) > self.two_row_ratio


class CropCache:
    """Decoded crops (OpenCV BGR) kept in memory up to a byte budget, else re-read."""

    def __init__(self, budget_bytes: int) -> None:
        self.budget = max(0, int(budget_bytes))
        self.used = 0
        self._imgs: dict[str, np.ndarray] = {}

    def get(self, path: Path) -> np.ndarray | None:
        """The decoded crop, or ``None`` if it cannot be read."""
        key = str(path)
        img = self._imgs.get(key)
        if img is not None:
            return img
        img = read_image(path, "bgr")  # OpenCV order, as the Python runtime fed PaddleOCR
        if img is not None and self.used + img.nbytes <= self.budget:
            self._imgs[key] = img
            self.used += img.nbytes
        return img


def load_label_file(labels: Path, image_dirs: Sequence[Path],
                    normalise: Callable[[str], str]) -> tuple[list[Crop], dict[str, int]]:
    """Parse ``name<TAB>label`` (dataset-2 labels.txt / PaddleOCR list) or
    ``name label`` lines. Labels starting with ``#`` (``#UNREADABLE``, PaddleOCR's
    ``###``) mean "no ground truth" and are skipped (counted as ``ignored_label``).

    Image paths resolve against ``image_dirs``, then ``<label folder>/images``,
    ``<label folder>/images/<split>`` (``test_labels.txt`` -> ``test``), the label
    file's folder and the current directory.
    """
    try:
        text = labels.read_text(encoding="utf-8-sig", errors="replace")
    except OSError as exc:
        raise ToolError(f"cannot read labels {labels}: {exc}") from exc
    split = re.sub(r"_(labels?|list)$", "", labels.stem)
    bases = list(image_dirs) + [labels.parent / "images", labels.parent / "images" / split,
                                labels.parent, Path.cwd()]
    crops: list[Crop] = []
    stats = Counter()
    for line in text.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if "\t" in line:
            rel, raw = line.split("\t", 1)
        else:
            parts = line.rsplit(None, 1)
            if len(parts) != 2:
                stats["malformed"] += 1
                continue
            rel, raw = parts
        rel, raw = rel.strip(), raw.strip()
        if raw.startswith("#"):  # "#UNREADABLE", PaddleOCR "###": no ground truth
            stats["ignored_label"] += 1
            continue
        label = normalise(raw)
        if not rel or not label:
            stats["empty_label"] += 1
            continue
        p = Path(rel)
        found = p if p.is_absolute() and p.is_file() else None
        if found is None and not p.is_absolute():
            for b in bases:
                if (b / p).is_file():
                    found = b / p
                    break
        if found is None:
            stats["missing_image"] += 1
            continue
        crops.append(Crop(found, label, raw))
    return crops, dict(stats)


# --------------------------------------------------------------------------- #
# evaluation
# --------------------------------------------------------------------------- #
def _bucket_len(n: int) -> str:
    return "<=6" if n <= 6 else ">=11" if n >= 11 else str(n)


def evaluate_model(model: OcrModel, crops: Sequence[Crop], images: CropCache,
                   rules: PlateRules, warmup: int, max_failures: int,
                   conf_agg: str = "mean") -> dict[str, Any]:
    """Run one model over all crops and compute its metrics.

    ``conf_agg`` (``mean`` | ``min``) picks the character-probability aggregate used for
    the accuracy-at-coverage table.
    """
    if conf_agg not in ("mean", "min"):
        raise ValueError(f"conf_agg must be mean|min, got {conf_agg!r}")
    conf_key = "conf" if conf_agg == "mean" else "min_conf"
    first = images.get(crops[0].path) if crops else None
    for _ in range(warmup if first is not None else 0):
        model.read(first)
    rows = []
    pre, inf, post = [], [], []
    for c in crops:
        img = images.get(c.path)
        if img is None:
            continue
        r = model.read(img)
        pre.append(r.pre_ms)
        inf.append(r.infer_ms)
        post.append(r.post_ms)
        pred = rules.norm(r.text)
        fc = rules.corrected(pred)
        rows.append({
            "image": str(c.path), "gt": c.label, "pred": pred, "pred_fc": fc, "raw": r.text,
            "conf": round(r.conf, 4), "min_conf": round(r.min_conf, 4),
            "exact": pred == c.label, "exact_fc": fc == c.label,
            "dist": edit_distance(pred, c.label),
            "valid": rules.valid(fc), "valid_raw": rules.valid(pred),
            "two_row": c.two_row, "specials": r.specials, "decode_path": r.path,
            "len_bucket": _bucket_len(len(c.label)), "family": rules.family(c.label),
        })
    n = len(rows)
    if n == 0:
        raise ToolError("no crop could be read")

    def summarise(sub: list[dict[str, Any]]) -> dict[str, Any]:
        m = len(sub)
        chars = sum(len(r["gt"]) for r in sub)
        return {"n": m,
                "exact": round(sum(r["exact"] for r in sub) / m, 4) if m else None,
                "cer": round(sum(r["dist"] for r in sub) / max(1, chars), 4) if m else None}

    exact = sum(r["exact"] for r in rows)
    valid_known = rules.is_valid is not None
    conf_table = []
    for t in CONF_THRESHOLDS:
        cov = [r for r in rows if r[conf_key] >= t]
        conf_table.append({"threshold": t, "coverage": round(len(cov) / n, 4),
                           "accuracy": round(sum(r["exact"] for r in cov) / len(cov), 4)
                           if cov else None})
    gate_table = []
    if valid_known:
        for t in CONF_THRESHOLDS:
            acc = [r for r in rows if r[conf_key] >= t and r["valid"]]
            gate_table.append({"threshold": t, "accepted": round(len(acc) / n, 4),
                               "precision": round(sum(r["exact_fc"] for r in acc) / len(acc), 4)
                               if acc else None})
    confusions = Counter()
    for r in rows:
        if not r["exact"] and len(r["pred"]) == len(r["gt"]):
            for g, p in zip(r["gt"], r["pred"]):
                if g != p:
                    confusions[f"{g}->{p}"] += 1
    buckets: dict[str, dict[str, Any]] = {}
    for key, label in (("len_bucket", "length"), ("family", "family")):
        groups: dict[str, list[dict[str, Any]]] = {}
        for r in rows:
            groups.setdefault(r[key], []).append(r)
        buckets[label] = {k: summarise(v) for k, v in sorted(groups.items())}
    buckets["rows"] = {"one_row": summarise([r for r in rows if not r["two_row"]]),
                       "two_row": summarise([r for r in rows if r["two_row"]])}
    failures = sorted((r for r in rows if not r["exact"]), key=lambda r: -r[conf_key])
    return {
        "model": str(model.path), "name": model.name, "type": model.kind,
        "bytes": model.path.stat().st_size, "notes": model.notes, "load_ms": model.load_ms,
        "decode": model.decode,
        "decode_paths": dict(sorted(Counter(r["decode_path"] for r in rows).items())),
        "input": {"height": model.preprocess.height, "width": model.preprocess.width,
                  "channels": model.preprocess.channels, "layout": model.preprocess.layout,
                  "dtype": model.preprocess.dtype},
        "n": n,
        "exact": round(exact / n, 4),
        "exact_count": exact,
        "exact_after_format_correct": round(sum(r["exact_fc"] for r in rows) / n, 4),
        "cer": round(sum(r["dist"] for r in rows) / max(1, sum(len(r["gt"]) for r in rows)), 4),
        "valid_rate": round(sum(bool(r["valid"]) for r in rows) / n, 4) if valid_known else None,
        "valid_raw_rate": (round(sum(bool(r["valid_raw"]) for r in rows) / n, 4)
                           if valid_known else None),
        "valid_but_wrong_rate": (round(sum(bool(r["valid"]) and not r["exact_fc"]
                                           for r in rows) / n, 4) if valid_known else None),
        "empty_rate": round(sum(not r["pred"] for r in rows) / n, 4),
        "mean_conf": round(float(np.mean([r["conf"] for r in rows])), 4),
        "mean_min_conf": round(float(np.mean([r["min_conf"] for r in rows])), 4),
        "special_tokens_skipped": sum(r["specials"] for r in rows),
        "conf_agg": conf_agg,
        "conf_table": conf_table,
        "gate_table": gate_table,
        "buckets": buckets,
        "top_confusions": confusions.most_common(15),
        "failures": [{k: r[k] for k in ("image", "gt", "pred", "pred_fc", "conf", "min_conf",
                                         "valid")}
                     for r in failures[:max_failures]],
        "latency_ms": {"pre": timing_stats(pre), "infer": timing_stats(inf),
                       "post": timing_stats(post),
                       "total": timing_stats([a + b + c for a, b, c in zip(pre, inf, post)])},
        "_rows": rows,
    }


def bench_models(models: Sequence[OcrModel], crops: Sequence[Crop], images: CropCache,
                 n: int, block: int = 10, rounds: int = 1) -> dict[str, Any]:
    """Interleaved inference-only latency of ``models`` on the first ``n`` crops
    (see :func:`tooling_common.interleaved_latency`)."""
    imgs = [im for im in (images.get(c.path) for c in crops[:max(0, n)]) if im is not None]
    runners = {m.name: session_runner(m.session, m.input_name,
                                      [m.preprocess(im) for im in imgs], label=m.name)
               for m in models}
    return {"crops": len(imgs), "block": block, "rounds": rounds,
            "models": interleaved_latency(runners, len(imgs), block, rounds)}


def render_markdown(report: dict[str, Any]) -> str:
    """Markdown summary + bucket tables."""
    ms = report["models"]
    d = report["data"]
    st = report["settings"]
    lines = [f"# OCR evaluation ({report['created']})", "",
             f"Data: {d['crops']} crops from {d['labels']} (two-row = h/w > "
             f"{st.get('two_row_ratio', TWO_ROW_RATIO)}; "
             f"{d['two_row']} two-row). Host: {report['host']['cpu']}, "
             f"{st['threads']} intra-op thread(s), ORT opt level {st['opt_level']}, batch 1. "
             f"valid fmt = Indian format check after format_correct.", ""]
    rows = []
    for m in ms:
        lat = m["latency_ms"]
        rows.append([m["name"], m["type"], f"{m['bytes'] / 1e6:.1f}",
                     fmt(m.get("load_ms", 0.0) / 1e3, 1),
                     f"{m['input']['height']}x{m['input']['width']}", m["n"], m["exact"],
                     m["exact_after_format_correct"], m["cer"], m["valid_rate"],
                     m["valid_but_wrong_rate"],
                     f"{fmt(lat['infer']['mean'], 1)} / {fmt(lat['infer']['p95'], 1)}",
                     f"{fmt(lat['total']['mean'], 1)} / {fmt(lat['total']['p95'], 1)}"])
    lines += ["## Summary", "", markdown_table(
        ["model", "type", "MB", "load s", "input", "n", "exact", "exact+fc", "CER", "valid fmt",
         "valid&wrong", "infer ms mean/p95", "total ms mean/p95"], rows), ""]
    for m in ms:
        if m["type"] == "ctc":
            paths = ", ".join(f"{k} {v}" for k, v in m.get("decode_paths", {}).items())
            lines.append(f"* {m['name']}: CTC decode {m.get('decode', 'greedy')}"
                         + (f" (final read from: {paths}; infer ms include the half-crop "
                            f"inferences of two-row splits)" if m.get("decode") == "runtime"
                            else ""))
    if any(m["type"] == "ctc" for m in ms):
        lines.append("")
    bench = report.get("latency_interleaved")
    if bench:
        lines += [f"## Inference latency, interleaved ({bench['crops']} crops x "
                  f"{bench['rounds']} round(s), rotating blocks of {bench['block']})", "",
                  markdown_table(["model", "mean ms", "p50 ms", "p95 ms"],
                                 [[name, fmt(s["mean"], 1), fmt(s["p50"], 1), fmt(s["p95"], 1)]
                                  for name, s in bench["models"].items()]), ""]
    for title, key in (("Rows (one-row vs two-row)", "rows"), ("Plate length", "length"),
                       ("Plate family", "family")):
        keys = sorted({k for m in ms for k in m["buckets"][key]})
        brow = []
        for k in keys:
            cells: list[Any] = [k]
            for m in ms:
                b = m["buckets"][key].get(k)
                cells.append("-" if not b or not b["n"] else
                             f"{b['exact']:.3f} / {b['cer']:.3f} (n={b['n']})")
            brow.append(cells)
        lines += [f"## {title}: exact / CER", "",
                  markdown_table(["bucket", *[m["name"] for m in ms]], brow), ""]
    crow = []
    for i, t in enumerate(CONF_THRESHOLDS):
        cells: list[Any] = [f">= {t}"]
        for m in ms:
            e = m["conf_table"][i]
            cells.append(f"{fmt(e['accuracy'])} @ {e['coverage']:.3f}")
        crow.append(cells)
    agg = st.get("conf_agg", "mean")
    lines += [f"## Accuracy @ coverage by {agg} character probability", "",
              markdown_table(["conf", *[m["name"] for m in ms]], crow), ""]
    if ms and all(m.get("gate_table") for m in ms):
        grow = []
        for i, t in enumerate(CONF_THRESHOLDS):
            cells = [f">= {t}"]
            for m in ms:
                e = m["gate_table"][i]
                cells.append(f"{fmt(e['precision'])} @ {e['accepted']:.3f}")
            grow.append(cells)
        lines += [f"## Acceptance gate ({agg} conf >= t and valid format): precision @ accepted",
                  "", markdown_table(["conf", *[m["name"] for m in ms]], grow), ""]
    lines += ["## Top confusions (gt->pred, same-length misreads)", ""]
    for m in ms:
        pairs = ", ".join(f"{p} x{n}" for p, n in m["top_confusions"][:10]) or "none"
        lines.append(f"* {m['name']}: {pairs}")
    lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    ap = argparse.ArgumentParser(
        description="Exact-match / format / latency evaluation of plate OCR ONNX models.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--models", nargs="+", required=True,
                    help="model specs: PATH or 'PATH|type=ctc|charset=dict.txt|...'")
    ap.add_argument("--labels", "--list", dest="labels", required=True,
                    help="labels.txt / PaddleOCR list ('path<TAB>label' per line)")
    ap.add_argument("--images", "--data-dir", dest="images", nargs="*", default=[],
                    help="folders the label paths are relative to")
    ap.add_argument("--n", type=int, default=0, help="random subset size (0 = all)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4, help="ORT intra-op threads (0 = all cores)")
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--opt-level", choices=("disable", "basic", "extended", "all"),
                    default="all")
    ap.add_argument("--ftz", action="store_true",
                    help="ORT flush-to-zero for every model (process-wide in ORT, so all models "
                         "of a run must agree). Only a measurement aid for files with subnormal "
                         "weights: ship and evaluate copies flushed by optimize_onnx.py instead")
    ap.add_argument("--ctc-decode", choices=DECODE_MODES, default="runtime",
                    help="CTC decode: runtime = anpr-core read_ctc (greedy, format-aware beam, "
                         "two-row split); greedy = plain greedy. |decode= overrides per model")
    ap.add_argument("--conf-agg", choices=("mean", "min"), default="mean",
                    help="character-probability aggregate for the coverage table")
    ap.add_argument("--bench-n", type=int, default=50,
                    help="crops for the interleaved latency benchmark across models "
                         "(needs >= 2 models; 0 = off)")
    ap.add_argument("--bench-block", type=int, default=10, help="crops per interleaving block")
    ap.add_argument("--bench-rounds", type=int, default=1, help="interleaved benchmark passes")
    ap.add_argument("--two-row-ratio", type=float, default=TWO_ROW_RATIO,
                    help="crops with height / width above this count as two-row plates")
    ap.add_argument("--rules", default="", help="plate rules module (default anpr/postprocess.py)")
    ap.add_argument("--max-failures", type=int, default=25, help="failures listed per model")
    ap.add_argument("--cache-mb", type=int, default=1024,
                    help="decoded crops kept in RAM between models (rest re-read from disk)")
    ap.add_argument("--out-json", default="")
    ap.add_argument("--out-md", default="")
    ap.add_argument("--preds-dir", default="", help="write per-crop predictions (JSONL) here")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)
    if min(args.n, args.warmup, args.threads, args.max_failures, args.cache_mb,
           args.bench_n) < 0:
        ap.error("--n, --warmup, --threads, --max-failures, --cache-mb and --bench-n "
                 "must be >= 0")
    if args.bench_block < 1 or args.bench_rounds < 1:
        ap.error("--bench-block and --bench-rounds must be >= 1")
    if not args.two_row_ratio > 0:
        ap.error("--two-row-ratio must be > 0")
    return args


def run(args: argparse.Namespace) -> dict[str, Any]:
    """Load data + models, evaluate, return the report (rows kept under ``_rows``)."""
    rules = load_plate_rules(Path(args.rules) if args.rules else None)
    labels = Path(args.labels)
    crops, stats = load_label_file(labels, [Path(p) for p in args.images], rules.norm)
    if not crops:
        raise ToolError(f"no usable crops in {labels} ({stats})")
    if stats:
        LOG.warning("label file issues: %s", stats)
    crops = sample_items(crops, args.n, args.seed)
    images = CropCache(args.cache_mb * 1024 * 1024)
    readable = []
    for c in crops:
        img = images.get(c.path)
        if img is not None:
            c.height, c.width = img.shape[:2]
            c.two_row_ratio = args.two_row_ratio
            readable.append(c)
    unreadable = len(crops) - len(readable)
    if unreadable:
        LOG.warning("%d unreadable crop(s) skipped", unreadable)
    crops = readable
    if not crops:
        raise ToolError("no readable crops")
    two_row = sum(c.two_row for c in crops)
    LOG.info("%d crops (%d two-row) from %s", len(crops), two_row, labels)
    models = load_models(args.models, args.threads, args.opt_level, args.ftz, args.ctc_decode,
                         rules.plate_valid if rules.is_valid is not None else None)
    results = []
    for model in models:
        LOG.info("%s: %s; %s", model.name, model.kind, "; ".join(model.notes))
        res = evaluate_model(model, crops, images, rules, args.warmup, args.max_failures,
                             args.conf_agg)
        LOG.info("%s: exact %.4f  exact+fc %.4f  CER %.4f  valid %s  infer %.1f ms (p95 %.1f)",
                 model.name, res["exact"], res["exact_after_format_correct"], res["cer"],
                 fmt(res["valid_rate"]), res["latency_ms"]["infer"]["mean"] or 0.0,
                 res["latency_ms"]["infer"]["p95"] or 0.0)
        results.append(res)
    bench = None
    if len(models) > 1 and args.bench_n > 0:
        LOG.info("interleaved latency benchmark: %d model(s) x %d crop(s) x %d round(s)",
                 len(models), min(args.bench_n, len(crops)), args.bench_rounds)
        bench = bench_models(models, crops, images, args.bench_n, args.bench_block,
                             args.bench_rounds)
        bench["threads"] = args.threads
    import onnxruntime

    return {
        "schema": SCHEMA,
        "created": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "data": {"labels": str(labels), "image_dirs": args.images, "crops": len(crops),
                 "two_row": two_row, "unreadable": unreadable, "label_issues": stats,
                 "subset": args.n, "seed": args.seed},
        "settings": {"threads": args.threads, "warmup": args.warmup,
                     "ftz": resolve_ftz(args.models, args.ftz), "process_ftz": process_ftz(),
                     "ctc_decode": args.ctc_decode,
                     "opt_level": args.opt_level, "rules": rules.source,
                     "conf_agg": args.conf_agg,
                     "normalise": "A-Z0-9 only, upper case",
                     "two_row_ratio": args.two_row_ratio,
                     "valid": "is_valid_indian_plate(format_correct(pred))"},
        "host": {"cpu": cpu_name(), "logical_cpus": os.cpu_count(),
                 "onnxruntime": onnxruntime.__version__, "python": sys.version.split()[0]},
        "models": results,
        "latency_interleaved": bench,
    }


def _safe_filename(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._") or "model"


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point; returns the process exit status."""
    args = parse_args(argv)
    configure_logging(args.verbose)
    try:
        report = run(args)
    except ToolError as exc:
        LOG.error("%s", exc)
        return 2
    except OSError as exc:  # disk full, permissions, vanished files
        LOG.error("I/O error: %s", exc)
        return 2
    except KeyboardInterrupt:
        LOG.error("interrupted")
        return 130
    rows_by_model = {m["name"]: m.pop("_rows") for m in report["models"]}
    md = render_markdown(report)
    try:
        if args.out_json:
            write_json(args.out_json, report)
        if args.out_md:
            write_text(args.out_md, md + "\n")
        if args.preds_dir:
            files = unique_names([_safe_filename(n) for n in rows_by_model])
            for fname, rows in zip(files, rows_by_model.values()):
                write_text(Path(args.preds_dir) / f"{fname}.preds.jsonl",
                           "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    except OSError as exc:
        LOG.error("cannot write report: %s", exc)
        return 2
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
