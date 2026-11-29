"""The OCR pipeline: scanner stage -> text detection -> text recognition -> ordered text.

    from ocr.pipeline import OcrPipeline
    result = OcrPipeline.load().run(Image.open("photo.jpg"))
    result["text"]; result["words"]; result["lines"]

Stage 1 is the existing page scanner (scanner.infer.detect + scanner.geometry.warp, weights unchanged).
It was trained on photos of a page lying on a surface, and its quad is not always exact, so its crop
is only used when it is safe (`scanner_decision`): the page must be found with enough confidence, and
the quad must contain the text that the detector finds on the uncropped photo. Otherwise the whole
photo goes on to OCR. This keeps scans and screenshots (no page border) from being cropped wrongly.

The scanner package's model code (scanner.infer, scanner.geometry) is imported only when the stage is
used (use_scanner=True); without it the pipeline needs only scanner/convert.py (to_rgb: Pillow and numpy).
"""
from __future__ import annotations

import os
import time

import numpy as np
from PIL import Image

from ocr import models
from ocr.common import ROOT, group_lines, model_files, union

MAX_SIDE = 2400  # px; larger photos are reduced first (the scanner's own working size)
# scanner confidence needed to use its crop: the scanner's own threshold, scanner.infer.MIN_CONFIDENCE
# (written out so that importing this module does not import the scanner; tests/test_ocr.py checks they match)
SCAN_MIN_CONF = 0.60
SCAN_MIN_TEXT_INSIDE = 0.98  # share of detected word centres that must lie inside the page quad
SCAN_MAX_AREA = 0.9  # a quad covering more of the photo than this changes nothing useful; skip the warp
SCAN_MIN_WORDS_KEPT = 0.98  # the flattened page must keep this share of the words found on the photo
SCAN_MIN_CONF_GAIN = 0.02  # ... and its mean recognition confidence must beat the photo's by this much (set on validation)
MIN_BOX = 3  # px


def to_rgb(image: Image.Image) -> Image.Image:
    """8-bit RGB copy of any PIL image: scanner.convert.to_rgb (alpha on white, 16-bit grey scaled)."""
    from scanner.convert import to_rgb as convert
    return convert(image)


def word_confidence(conf: float) -> float:
    """A word's confidence as the pipeline stores it (4 decimals)."""
    return round(float(conf), 4)


def line_confidence(word_confidences) -> float:
    """A line's confidence as the pipeline reports it: the mean of its stored word confidences, rounded to
    4 decimals. ocr.scan.choose_reading compares the handwriting confidence against this value, so the
    annotated-crop benchmark uses this function too (benchmarks/run_handwriting.read_pages)."""
    return round(float(np.mean([word_confidence(c) for c in word_confidences])), 4)


def _mean_conf(rec: list[tuple[str, float]]) -> float:
    return float(np.mean([c for _, c in rec])) if rec else 0.0


def _inside(points: np.ndarray, quad: np.ndarray) -> np.ndarray:
    """Which points lie inside a convex quad or on its boundary. The corners may run either way round."""
    points = np.asarray(points, float).reshape(-1, 2)
    quad = np.asarray(quad, float)
    cross = np.stack([(b[0] - a[0]) * (points[:, 1] - a[1]) - (b[1] - a[1]) * (points[:, 0] - a[0])
                      for a, b in zip(quad, np.roll(quad, -1, 0))], 1)
    return (cross >= -1e-9).all(1) | (cross <= 1e-9).all(1)


def scanner_decision(page: dict, boxes: np.ndarray, W: int, H: int) -> tuple[bool, str]:
    """Use the scanner's crop? (decision, reason). page is scanner.infer.detect's result."""
    if not page["page_found"]:
        return False, "no page found"
    if page["confidence"] < SCAN_MIN_CONF:
        return False, f"confidence {page['confidence']:.2f} below {SCAN_MIN_CONF}"
    from scanner import geometry as geo
    q = np.asarray(page["corners"], float)
    if geo._area(q) / (W * H) > SCAN_MAX_AREA:
        return False, "page fills the photo"
    if len(boxes) == 0:
        return False, "no text detected to check the crop against"
    centres = np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2], 1)
    share = float(_inside(centres, q).mean())
    if share < SCAN_MIN_TEXT_INSIDE:
        return False, f"crop would lose text ({share:.0%} of words inside)"
    return True, "page found and all text inside"


def load_scanner_model(model_root: str | None = None):
    """The page scanner's model bundle, or None when there is none. With a model_root (default
    ocr.common.MODEL_ROOT) other than the repository, its models/scanner_real.joblib (else
    models/scanner.joblib) is used when present; otherwise the scanner package's own model."""
    from ocr import common
    from scanner import infer as scanner_infer
    root = os.path.abspath(model_root) if model_root else common.MODEL_ROOT
    if root != ROOT:
        files = model_files(root)
        for key in ("scanner_real", "scanner_synthetic"):
            if os.path.exists(files[key]):
                return scanner_infer.load_model(files[key])
    return scanner_infer.load_model()


class OcrPipeline:
    """Holds the three models. `run` is safe to call repeatedly."""

    def __init__(self, det_model, rec_model, use_scanner: bool = True, name: dict | str = "custom",
                 model_root: str | None = None):
        """model_root: look for the page scanner's model there first (ocr.common.model_files), else use the
        scanner package's own (scanner.infer.load_model()), as without it."""
        self.det = models.det_predictor(det_model)
        self.rec = models.rec_predictor(rec_model)
        self.use_scanner = use_scanner
        self.scanner_model = load_scanner_model(model_root) if use_scanner else None
        self.name = name

    @classmethod
    def load(cls, weights: str = "finetuned", use_scanner: bool = True,
             model_root: str | None = None) -> "OcrPipeline":
        """weights: "finetuned" (models/ocr/*.pt) or "pretrained" (docTR weights, no fine-tuning).

        model_root: a folder laid out like this repository to take the fine-tuned checkpoints (and the page
        scanner's model, if it holds one) from; default ocr.common.MODEL_ROOT (the repository, or
        $OCR_MODEL_ROOT)."""
        if weights not in ("finetuned", "pretrained"):
            raise ValueError("weights must be 'finetuned' or 'pretrained'")
        ft = weights == "finetuned"
        if model_root:
            files = model_files(model_root)
            det_path, rec_path = files["detector"], files["recogniser"]
        else:
            det_path, rec_path = models.DET_CKPT, models.REC_CKPT  # looked up here so tests can replace them
        # a stage with no fine-tuned checkpoint in models/ocr keeps its pretrained weights
        det = det_path if ft and os.path.exists(det_path) else None
        rec = rec_path if ft and os.path.exists(rec_path) else None
        if ft and rec is None and det is None:
            raise FileNotFoundError(f"no fine-tuned checkpoint in {os.path.dirname(rec_path)}; "
                                    "use weights='pretrained'")
        name = {"detector": "finetuned" if det else "pretrained", "recogniser": "finetuned" if rec else "pretrained"}
        return cls(models.load_det(ckpt=det), models.load_rec(ckpt=rec), use_scanner, name, model_root=model_root)

    def detect(self, img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Word boxes (N, 4) in pixels of img and their detection scores."""
        out = self.det([img])[0]["words"]
        H, W = img.shape[:2]
        boxes = np.clip(out[:, :4] * np.array([W, H, W, H]), 0, [W, H, W, H])
        keep = (boxes[:, 2] - boxes[:, 0] >= MIN_BOX) & (boxes[:, 3] - boxes[:, 1] >= MIN_BOX)
        return boxes[keep], out[keep, 4]

    def recognise(self, img: np.ndarray, boxes: np.ndarray) -> list[tuple[str, float]]:
        crops = [img[int(y0):int(np.ceil(y1)), int(x0):int(np.ceil(x1))] for x0, y0, x1, y1 in boxes]
        return [(t, float(c)) for t, c in self.rec(crops)] if crops else []

    def run(self, image: Image.Image, keep_first_pass: bool = False, keep_page: bool = False) -> dict:
        """Full pipeline on one photo or scan. Returns the result dict described in README.md.

        keep_first_pass adds "first_pass_boxes" (the detector's word boxes on the uncropped photo, in
        source pixels) and "first_pass_text" (the text read without the scanner's crop); the evaluation
        uses them to score detection and the scanner-stage ablation without a second run.
        keep_page adds "page_image": the RGB array the boxes refer to (the photo, or the flattened page)."""
        t0 = time.perf_counter()
        img = to_rgb(image)
        W0, H0 = img.size
        s = min(1.0, MAX_SIDE / max(W0, H0))
        if s < 1:
            img = img.resize((max(1, int(W0 * s)), max(1, int(H0 * s))), Image.BOX, reducing_gap=3.0)
        W, H = img.size
        arr = np.asarray(img)
        boxes, scores = self.detect(arr)
        rec = self.recognise(arr, boxes)
        first_pass = (boxes / s).round(1).tolist()
        first_text = "\n".join(" ".join(rec[w][0] for w in ln) for ln in group_lines(boxes))
        scan = {"used": False, "reason": "scanner stage disabled", "page_found": None, "confidence": None,
                "corners": None}
        to_source = None  # maps page pixels back to the pixels of the working photo
        if self.use_scanner and self.scanner_model is not None:
            from scanner import geometry as geo
            from scanner import infer as scanner_infer
            page = scanner_infer.detect(img, self.scanner_model)
            used, reason = scanner_decision(page, boxes, W, H)
            scan = {"used": used, "reason": reason, "page_found": bool(page["page_found"]),
                    "confidence": round(float(page["confidence"]), 3),
                    "corners": (np.asarray(page["corners"], float) / s).round(1).tolist()}
            if used:  # read the flattened page too, and keep it only if it reads at least as well
                q = np.asarray(page["corners"], float)
                flat = geo.warp(img, q)
                pw, ph = flat.size
                arr2 = np.asarray(flat)
                boxes2, scores2 = self.detect(arr2)
                rec2 = self.recognise(arr2, boxes2)
                c1, c2 = _mean_conf(rec), _mean_conf(rec2)
                scan["read_confidence"] = {"whole_photo": round(c1, 4), "crop": round(c2, 4)}
                if len(boxes2) >= SCAN_MIN_WORDS_KEPT * len(boxes) and c2 >= c1 + SCAN_MIN_CONF_GAIN:
                    to_source = geo.homography(np.array([[0, 0], [pw, 0], [pw, ph], [0, ph]], float), q)
                    arr, boxes, scores, rec = arr2, boxes2, scores2, rec2
                else:
                    scan["used"] = False
                    scan["reason"] = "the crop does not read better than the whole photo"
        elif self.use_scanner:
            scan["reason"] = "scanner model file missing"
        words = []
        for (x0, y0, x1, y1), sc, (text, conf) in zip(boxes, scores, rec):
            quad = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)
            if to_source is not None:
                hq = np.hstack([quad, np.ones((4, 1))]) @ to_source.T
                quad = hq[:, :2] / hq[:, 2:]
            words.append({"text": text, "confidence": word_confidence(conf), "detection_score": round(float(sc), 4),
                          "box": [round(float(v), 1) for v in (x0, y0, x1, y1)],
                          "source_quad": (quad / s).round(1).tolist()})
        lines = []
        for ln in group_lines(boxes):
            for w in ln:
                words[w]["line"] = len(lines)
            lines.append({"text": " ".join(words[w]["text"] for w in ln), "words": ln,
                          "box": [round(v, 1) for v in union(boxes[ln])],
                          "confidence": line_confidence([words[w]["confidence"] for w in ln])})
        extra = {"first_pass_boxes": first_pass, "first_pass_text": first_text} if keep_first_pass else {}
        if keep_page:
            extra["page_image"] = arr
        return {**extra, "text": "\n".join(ln["text"] for ln in lines), "lines": lines, "words": words,
                "page": {"width": int(arr.shape[1]), "height": int(arr.shape[0]),
                         "is_scanner_crop": bool(scan["used"])},
                "source": {"width": W0, "height": H0}, "scanner": scan, "models": self.name,
                "seconds": round(time.perf_counter() - t0, 3)}
