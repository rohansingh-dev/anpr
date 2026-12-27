"""Awiros/anpr-ocr wrapper (PP-OCRv5: SVTR_HGNet, 37.3M, 3x48x320).

Prod path: export Paddle weights -> ONNX (FP16 / INT8) once, then this
class runs pure ONNX Runtime / OpenVINO. Batch across tracks/cams.

Mock mode (no weights file): returns [] so pipeline stays testable.
Greedy CTC decode over charset 0-9A-Z.
"""
from __future__ import annotations
from typing import List
import numpy as np

TARGET_H, TARGET_W = 48, 320


def preprocess_crop(crop: np.ndarray) -> np.ndarray:
    """Resize to 320x48 KEEPING aspect ratio, pad right with zeros, [0,1].

    Never squash aspect: squashing a 4:1 plate into 320x48 destroys glyphs
    and was the cause of letter-dropping reads (verified side-by-side).
    [0,1] with no mean/std matches the PaddleOCR train/eval pipeline."""
    h, w = TARGET_H, TARGET_W
    ih, iw = crop.shape[:2]
    r = h / max(1, ih)
    nw = min(int(iw * r), w)
    try:
        import cv2
        rs = cv2.resize(crop, (nw, h), interpolation=cv2.INTER_LINEAR)
        if rs.ndim == 2:
            rs = cv2.cvtColor(rs, cv2.COLOR_GRAY2BGR)
        canvas = np.zeros((h, w, 3), dtype=np.uint8)
        canvas[:, :nw] = rs
        img = canvas
    except ImportError:
        ys = (np.linspace(0, ih - 1, h)).astype(int)
        xs = (np.linspace(0, iw - 1, nw)).astype(int)
        img = crop[ys][:, xs]
        if img.ndim == 2:
            img = np.stack([img] * 3, -1)
        canvas = np.zeros((h, w, 3), dtype=np.uint8)
        canvas[:, :nw] = img
        img = canvas
    return img.transpose(2, 0, 1).astype(np.float32) / 255.0


def calibrated_conf(confs, margins, text, cap_invalid=True):
    """Mean top-1 prob x certainty factor; format-invalid reads are capped.

    Old code averaged raw max-logits (not probabilities) and ignored
    winners' margins, so truncated/wrong reads scored 0.99. Softmax probs
    + (p1-p2) margin make the score mean "how sure", and anything failing
    the Indian-format check can never claim >= 0.5. Human-in-the-loop
    surfaces (demo / review) pass cap_invalid=False: the person validates
    each image, so they see the model's true confidence.
    """
    from .postprocess import is_valid_indian_plate as _valid
    if not confs:
        return 0.0
    base = sum(confs) / len(confs)
    cert = sum(margins) / len(margins) if margins else 1.0
    conf = base * (0.5 + 0.5 * max(0.0, min(1.0, cert)))
    if cap_invalid and not _valid(text):
        conf = min(conf, 0.49)
    return round(conf, 4)


def _enable_cuda_dlls() -> None:
    """Expose pip-installed NVIDIA DLLs (cudart/cublas/cudnn) to ORT-gpu.

    onnxruntime-gpu resolves CUDA/cuDNN by bare DLL name; the nvidia-*
    wheels sit outside PATH. Prepend their dirs to PATH BEFORE loading
    anything (cuDNN aborts the process if sibling components such as
    cudnn_ops_infer64_8.dll cannot be located), then preload the main
    DLLs by absolute path so ORT's by-name lookups reuse them."""
    import ctypes
    import glob
    import os
    import site
    from pathlib import Path

    dirs, dlls = [], []
    for sp in site.getsitepackages():
        nv = Path(sp) / "nvidia"
        if not nv.is_dir():
            continue
        for sub in ("cuda_runtime", "cublas", "cudnn", "cuda_nvrtc"):
            bin_dir = nv / sub / "bin"
            if bin_dir.is_dir():
                dirs.append(str(bin_dir))
                dlls.extend(sorted(glob.glob(str(bin_dir / "*.dll"))))
    if not dirs:
        return
    os.environ["PATH"] = os.pathsep.join(
        dirs + [os.environ.get("PATH", "")])
    for d in dirs:
        try:
            os.add_dll_directory(d)
        except (OSError, AttributeError):
            pass

    def _rank(f):
        b = os.path.basename(f).lower()
        if "cudart" in b:
            return 0
        if "cublas" in b:
            return 1
        if b.startswith("cudnn64"):
            return 2
        return 3

    for f in sorted(dlls, key=lambda x: (_rank(x), x)):
        try:
            ctypes.WinDLL(f)
        except OSError:
            pass


def _make_session(ort, model_path, opts, provider):
    """ORT session with a graceful CPU fallback when CUDA init fails."""
    provs = (["CPUExecutionProvider"] if provider == "cpu"
             else ["CUDAExecutionProvider", "CPUExecutionProvider"])
    try:
        return ort.InferenceSession(model_path, opts, providers=provs)
    except Exception as e:
        if provs[0] == "CUDAExecutionProvider":
            import sys
            print("PlateOCR: CUDA session failed (%s); using CPU" % e,
                  file=sys.stderr)
            return ort.InferenceSession(model_path, opts,
                                        providers=["CPUExecutionProvider"])
        raise


class PlateOCR:
    def __init__(self, weights: str | None = None,
                 charset: str = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ",
                 dict_path: str | None = "models/awiros/en_dict.txt",
                 provider: str = "auto",
                 nrtr_weights: str | bool | None = "auto"):
        # provider: "cpu", "cuda" or "auto" (cuda when onnxruntime-gpu is
        # present; silent CPU fallback if CUDA init fails).
        if provider == "auto":
            try:
                import onnxruntime as _ort_auto
                provider = ("cuda" if "CUDAExecutionProvider"
                            in _ort_auto.get_available_providers() else "cpu")
            except Exception:
                provider = "cpu"
        if provider != "cpu":
            _enable_cuda_dlls()
        # Exact class mapping comes from the training dict (63 chars + blank@0).
        # Indian plates are uppercase; lowercase indices can occur on garbage
        # crops and are passed through (regex downstream rejects them).
        if dict_path:
            try:
                from pathlib import Path
                chars = [l.rstrip("\n") for l in Path(dict_path).read_text().splitlines()]
                chars = [c for c in chars if c != ""]
                if " " not in chars:
                    chars.append(" ")  # use_space_char=True at train time
                charset = "".join(chars)
            except OSError:
                pass
        self.charset = charset
        self.session = None
        if weights:
            try:
                import onnxruntime as ort
                from pathlib import Path
                if Path(weights).exists():
                    opts = ort.SessionOptions()
                    # BASIC opt: FULL graph optimization costs minutes on first
                    # CPU load for a 37M-param net; BASIC loads in seconds.
                    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
                    opts.intra_op_num_threads = 8
                    self.session = _make_session(ort, weights, opts, provider)
            except ImportError:
                self.session = None

        # NRTR head (the accurate one): primary reader when the export is
        # present, detected as a sibling of the CTC onnx. "auto" = look for
        # models/anpr_ocr_nrtr.onnx + anpr_ocr_nrtr_charset.txt next to it.
        self.nrtr_session = None
        self.nrtr_name = None
        self.nrtr_charset = None
        if self.session is not None and nrtr_weights is not False:
            from pathlib import Path
            nw = nrtr_weights
            if nw == "auto":
                cand = Path(weights).with_name("anpr_ocr_nrtr.onnx")
                nw = str(cand) if cand.exists() else None
            if nw and Path(nw).exists():
                try:
                    import onnxruntime as ort
                    opts2 = ort.SessionOptions()
                    opts2.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
                    opts2.intra_op_num_threads = 8
                    self.nrtr_session = _make_session(ort, nw, opts2, provider)
                    self.nrtr_name = self.nrtr_session.get_inputs()[0].name
                    cf = Path(nw).with_name("anpr_ocr_nrtr_charset.txt")
                    self.nrtr_charset = cf.read_text(encoding="utf-8").splitlines()
                    if not self.nrtr_charset:
                        self.nrtr_session = None
                except Exception:
                    self.nrtr_session = None

    def read_batch(self, crops: List[np.ndarray]) -> List[str]:
        return [r["text"] for r in self.read_detailed(crops)]

    def _run_part(self, name, part):
        import numpy as _np
        x = _np.expand_dims(preprocess_crop(part), 0)
        l = self.session.run(None, {name: x})[0][0]
        # The export emits probability-scale outputs (max ~1.0), not raw
        # logits; softmax only when the range says otherwise, otherwise a
        # second softmax would flatten everything to uniform.
        if l.max() > 1.0 or l.min() < 0.0:
            e = _np.exp(l - l.max(-1, keepdims=True))
            p = e / e.sum(-1, keepdims=True)
        else:
            p = l / l.sum(-1, keepdims=True)
        ids = p.argmax(-1)
        second = _np.partition(p, -2, axis=-1)[:, -2]
        top1 = p.max(-1)
        prev, chars, cs, ms = -1, [], [], []
        for t, i in enumerate(ids):
            if i != prev and i != 0 and 1 <= i <= len(self.charset):
                chars.append(self.charset[i - 1])
                cs.append(float(top1[t]))
                ms.append(float(top1[t] - second[t]))
            prev = i
        return "".join(chars), cs, ms, l

    def _run_part_clahe(self, name, part, logits):
        """Retry path: CLAHE contrast boost + beam search. Returns (text, confs, used)."""
        from .decode import beam_read
        from .postprocess import is_valid_indian_plate as _valid
        import cv2 as _cv
        import numpy as _np
        lab = _cv.cvtColor(part, _cv.COLOR_BGR2LAB)
        lab[:, :, 0] = _cv.createCLAHE(clipLimit=2.5).apply(lab[:, :, 0])
        alt = _cv.cvtColor(lab, _cv.COLOR_LAB2BGR)
        x = _np.expand_dims(preprocess_crop(alt), 0)
        l2 = self.session.run(None, {name: x})[0][0]
        bt, bc = beam_read(l2, self.charset, _valid)
        if bt and (_valid(bt) or bc > 0.5):
            return bt, [bc] * max(1, len(bt)), True
        return None

    def _nrtr_read(self, crop):
        """One NRTR greedy pass. Returns (text, char_probs).

        Mirrors the release NRTRLabelDecode: stop reading at EOS ("</s>"),
        skip out-of-range ids, strip + upper."""
        import numpy as _np
        x = _np.expand_dims(preprocess_crop(crop), 0)
        probs = self.nrtr_session.run(None, {self.nrtr_name: x})[0][0]  # [T, V]
        ids = probs.argmax(-1)
        ps = probs.max(-1)
        chars, cs = [], []
        for i, p in zip(ids, ps):
            i = int(i)
            if i >= len(self.nrtr_charset):
                continue
            c = self.nrtr_charset[i]
            if c == "</s>":
                break
            chars.append(c)
            cs.append(float(p))
        return "".join(chars).strip().upper(), cs

    def _nrtr_clahe(self, crop):
        """NRTR retry on a CLAHE-boosted crop; accepted only if format-valid."""
        from .postprocess import is_valid_indian_plate as _valid
        import cv2 as _cv
        lab = _cv.cvtColor(crop, _cv.COLOR_BGR2LAB)
        lab[:, :, 0] = _cv.createCLAHE(clipLimit=2.5).apply(lab[:, :, 0])
        alt = _cv.cvtColor(lab, _cv.COLOR_LAB2BGR)
        text, cs = self._nrtr_read(alt)
        if text and _valid(text):
            return text, calibrated_conf(cs, [], text)
        return None

    def read_detailed(self, crops: List[np.ndarray], cap_invalid: bool = True) -> List[dict]:
        """Primary reader: NRTR when exported (accurate on hard crops), else
        greedy CTC with confidence = mean char prob over emitted chars.

        Runs one crop per session call: the exports are static batch-1, and a
        stacked batch is rejected with INVALID_ARGUMENT.
        Row policy: whole crop is read first and wins if format-valid; only
        on failure and a tall crop (w/h < 2.4) is it split top/bottom and read
        in row order (a width-ordered CTC interleaves two-row plates).
        cap_invalid=False returns uncapped confidences (demo/review UI where
        the human validates each image)."""
        if self.session is None or not crops:
            return []
        from .postprocess import is_valid_indian_plate as _valid
        from .decode import beam_read
        name = self.session.get_inputs()[0].name
        out = []
        for crop in crops:
            h, w = crop.shape[:2]
            split = False
            if self.nrtr_session is not None:
                text, cs = self._nrtr_read(crop)
                conf = calibrated_conf(cs, [], text, cap_invalid=cap_invalid)
                # CLAHE retry only when the model is unsure (or read nothing):
                # a confident-but-format-invalid read is usually a real oddity
                # (e.g. RJ45CG1), and NRTR needs no row-split like CTC does.
                raw = (sum(cs) / len(cs)) if cs else 0.0
                if not _valid(text) and raw < 0.75:
                    alt = self._nrtr_clahe(crop)
                    if alt is not None:
                        text, conf = alt
                out.append({"text": text,
                            "conf": conf,
                            "split": split})
                continue
            text, confs, margins, l0 = self._run_part(name, crop)
            conf = calibrated_conf(confs, margins, text, cap_invalid=cap_invalid)
            split = False
            # level 2: beam search over the SAME logits (free) when greedy fails
            if not _valid(text):
                bt, bc = beam_read(l0, self.charset, _valid)
                if bt and (_valid(bt) or bc > conf):
                    text, conf = bt, (bc if _valid(bt) else (min(bc, 0.49) if cap_invalid else bc))
                    confs = [conf] * max(1, len(bt))
            # level 3: split rows for tall crops, or CLAHE retry for hard crops
            if not _valid(text) and w / max(1, h) < 2.4 and h >= 30:
                mid = h // 2
                ov = max(4, h // 10)
                t1, c1, m1, _ = self._run_part(name, crop[:mid + ov])
                t2, c2, m2, _ = self._run_part(name, crop[mid - ov:])
                if t1 and t2 and t1[-1] == t2[0]:
                    t2 = t2[1:]
                combo = t1 + t2
                if _valid(combo) or (combo and not text):
                    text, confs, margins, split = combo, c1 + c2, m1 + m2, True
                    conf = calibrated_conf(confs, margins, text, cap_invalid=cap_invalid)
            if not _valid(text):
                alt = self._run_part_clahe(name, crop, None)
                if alt is not None:
                    text, confs, _ = alt
                    conf = confs[0] if _valid(text) else (min(confs[0], 0.49) if cap_invalid else confs[0])
            out.append({"text": text,
                        "conf": conf,
                        "split": split})
        return out

    def _ctc_greedy(self, logits: np.ndarray) -> str:
        ids = logits.argmax(-1)
        prev, out = -1, []
        for i in ids:
            if i != prev and i != 0:  # 0 = blank
                if 1 <= i <= len(self.charset):
                    out.append(self.charset[i - 1])
            prev = i
        return "".join(out)
