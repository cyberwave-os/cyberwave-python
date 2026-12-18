"""ONNX Runtime inference backend.

Supports ``.onnx`` models exported from frameworks like Ultralytics,
PyTorch, or TensorFlow.  Automatically selects CUDA or CPU execution
providers based on the requested device.

Two YOLO-family output layouts are handled:

1. Anchor / one-to-many head (YOLOv5 … YOLO11, plus YOLO26 exported
   with ``end2end=False``):
   ``[batch, 4 + num_classes (+ K*kp_dim), num_anchors]`` where the
   leading four values per anchor are ``cx, cy, w, h`` and the
   remaining columns are per-class confidence scores (optionally
   followed by ``K*kp_dim`` keypoint values for pose models).
   These exports require greedy per-class NMS post-processing, which
   :func:`_postprocess` applies.

2. End-to-end / one-to-one head (YOLO26 default export, YOLOv10):
   ``[batch, max_det, 6]`` where each row is
   ``[x1, y1, x2, y2, conf, class_id]``.  Task variants append extra
   per-detection columns (segmentation mask coefficients, pose
   keypoints, OBB angle) but the leading six fields are unchanged.
   Suppression is folded into the model graph by consistent dual-
   assignment training, so the runtime returns the boxes verbatim —
   no anchor decoding, no NMS.  :func:`_postprocess_e2e` handles these
   layouts (mask/keypoint columns are ignored until a dedicated
   decoder lands).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from math import isqrt
from pathlib import Path
from typing import Any

import numpy as np

from cyberwave.models.runtimes.base import ModelRuntime
from cyberwave.models.types import (
    BoundingBox,
    Detection,
    DetectionResult,
    EmbeddingResult,
    PredictionResult,
)

logger = logging.getLogger(__name__)

# End-to-end exports cap at ``max_det`` (300 by default; may be raised at
# export time).  Anchor one-to-many heads emit ~8400 rows at 640×640 —
# use the row count to disambiguate seg e2e ``(max_det, 6+nm)`` from a
# rare ``(8400, 6+nm)`` anchor layout with the same feat_dim.
_E2E_MAX_DET_ROWS = 1200
_E2E_DETECT_FEAT_DIM = 6
_E2E_OBB_FEAT_DIM = 7  # base six + rotation angle
_E2E_POSE_FEAT_DIM = 57  # base six + 17 keypoints × 3
_E2E_MAX_MASK_COEFFS = 256


@dataclass
class _Siglip2Encoder:
    session: Any
    image_size: tuple[int, int]

    def predict(self, frame: Any) -> EmbeddingResult:
        from PIL import Image

        if isinstance(frame, Image.Image):
            image = frame.convert("RGB")
        else:
            # Camera frames from the worker are OpenCV BGR arrays.
            array = np.asarray(frame)
            if array.dtype != np.uint8 or array.ndim != 3 or array.shape[-1] != 3:
                raise ValueError(
                    "SigLIP 2 expects a PIL image or an HWC uint8 BGR frame"
                )
            image = Image.fromarray(array[:, :, ::-1])
        resized = image.resize(self.image_size, Image.Resampling.BILINEAR)
        pixels = np.asarray(resized, dtype=np.float32)
        pixels = np.ascontiguousarray((pixels / 127.5 - 1).transpose(2, 0, 1)[None])
        (pooled,) = self.session.run(["pooler_output"], {"pixel_values": pixels})
        if pooled.shape != (1, 768):
            raise ValueError(f"Unexpected SigLIP 2 pooled output shape: {pooled.shape}")
        vector = pooled[0].astype(np.float32, copy=False)
        norm = np.linalg.norm(vector)
        if not np.isfinite(norm) or norm == 0:
            raise ValueError("SigLIP 2 returned an invalid embedding")
        return EmbeddingResult(vector=vector / norm)


class OnnxRuntime(ModelRuntime):
    """Runtime backend for ONNX models via ``onnxruntime``."""

    name = "onnxruntime"

    def is_available(self) -> bool:
        try:
            import onnxruntime  # noqa: F401

            return True
        except ImportError:
            return False

    def load(
        self,
        model_path: str,
        *,
        device: str | None = None,
        model_kind: str | None = None,
        **kwargs: Any,
    ) -> Any:
        import onnxruntime as ort

        providers: list[Any] = []
        if device and device.startswith("cuda"):
            if (
                model_kind == "embedding"
                and "TensorrtExecutionProvider" in ort.get_available_providers()
            ):
                path = Path(model_path)
                cache = path.parent / ".trt-cache" / path.stem
                options: dict[str, Any] = {"trt_fp16_enable": True}
                try:
                    cache.mkdir(parents=True, exist_ok=True)
                except OSError:
                    logger.warning(
                        "Could not create TensorRT cache at %s", cache, exc_info=True
                    )
                else:
                    options.update(
                        trt_engine_cache_enable=True,
                        trt_engine_cache_path=str(cache),
                        trt_timing_cache_enable=True,
                        trt_timing_cache_path=str(cache),
                    )
                providers.append(("TensorrtExecutionProvider", options))
            providers.append("CUDAExecutionProvider")
        providers.append("CPUExecutionProvider")

        session = ort.InferenceSession(model_path, providers=providers)
        logger.info(
            "ONNX session created with providers %s",
            session.get_providers(),
        )
        inputs = session.get_inputs()
        if len(inputs) == 1 and inputs[0].name == "pixel_values":
            shape = inputs[0].shape
            outputs = {output.name: output.shape for output in session.get_outputs()}
            pooled = outputs.get("pooler_output")
            if (
                len(shape) == 4
                and (shape[1] == 3 or isinstance(shape[1], str))
                and pooled is not None
                and len(pooled) == 2
                and pooled[-1] == 768
            ):
                height, width = shape[2:]
                if all(isinstance(size, int) and size > 0 for size in (height, width)):
                    return _Siglip2Encoder(session, (width, height))
                # The catalog export declares symbolic image axes, but its
                # patch sequence is fixed by the positional embeddings.
                hidden = outputs.get("last_hidden_state")
                if hidden and len(hidden) == 3 and isinstance(hidden[1], int):
                    patches = isqrt(hidden[1])
                    if patches and patches * patches == hidden[1]:
                        size = patches * 16  # SigLIP B/16 patch size
                        return _Siglip2Encoder(session, (size, size))
        if model_kind == "embedding":
            raise ValueError(
                "ONNX model does not expose the SigLIP 2 image embedding signature"
            )
        return session

    def predict(
        self,
        model_handle: Any,
        input_data: Any,
        *,
        confidence: float = 0.5,
        classes: list[str] | None = None,
        iou: float = 0.7,
        **kwargs: Any,
    ) -> PredictionResult:
        """Run inference and return post-processed detections.

        ``iou`` is the IoU threshold used by per-class non-max suppression.
        The default (``0.7``) matches Ultralytics' :py:meth:`YOLO.predict`
        default so swapping ``yolov8s.pt`` for ``yolov8s.onnx`` produces
        the same number of boxes per object.  Pass ``iou=1.0`` to disable
        NMS and return every anchor that crosses ``confidence``.
        """
        if isinstance(model_handle, _Siglip2Encoder):
            return model_handle.predict(input_data)
        session = model_handle
        meta = session.get_modelmeta()
        class_names: dict[int, str] = _parse_class_names(meta)
        num_keypoints, kp_dim = _parse_kpt_shape(meta)

        input_name = session.get_inputs()[0].name
        input_shape = session.get_inputs()[0].shape  # e.g. [1, 3, 640, 640]

        img_h, img_w = 0, 0
        if isinstance(input_data, np.ndarray) and input_data.ndim >= 2:
            img_h, img_w = input_data.shape[:2]

        tensor = _preprocess(input_data, input_shape)
        outputs = session.run(None, {input_name: tensor})
        raw_output = outputs[0]  # [batch, num_detections, 4+num_classes(+kp_dim*K)]

        detections = _postprocess(
            raw_output,
            confidence=confidence,
            classes=classes,
            class_names=class_names,
            img_w=img_w,
            img_h=img_h,
            input_shape=input_shape,
            num_keypoints=num_keypoints,
            kp_dim=kp_dim,
            iou=iou,
        )
        return DetectionResult(detections, raw=outputs)


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------


def _parse_class_names(meta: Any) -> dict[int, str]:
    """Extract ``{idx: name}`` map from ONNX model metadata.

    Ultralytics-exported ONNX models store a ``names`` key in custom
    metadata with a Python dict literal like ``{0: 'person', 1: 'car'}``.
    """
    props = meta.custom_metadata_map if meta else {}
    raw = props.get("names", "")
    if not raw:
        return {}
    # Tight catch — ast.literal_eval raises ValueError/SyntaxError on garbage,
    # and the dict comprehension can raise TypeError on non-int keys.
    try:
        import ast

        parsed = ast.literal_eval(raw)
        if isinstance(parsed, dict):
            return {int(k): str(v) for k, v in parsed.items()}
    except (ValueError, SyntaxError, TypeError) as exc:
        logger.warning("Could not parse ONNX 'names' metadata %r: %s", raw, exc)
    return {}


def _parse_kpt_shape(meta: Any) -> tuple[int, int]:
    """Extract ``(K, dim)`` from Ultralytics pose model metadata.

    Pose exports include ``kpt_shape`` (e.g. ``[17, 3]``) in
    ``custom_metadata_map``; ``dim`` is ``3`` for ``(x, y, visibility)``
    and ``2`` for visibility-less variants.  Returns ``(0, 0)`` for
    non-pose models so callers can short-circuit on ``num_keypoints == 0``.
    """
    props = meta.custom_metadata_map if meta else {}
    raw = props.get("kpt_shape", "")
    if not raw:
        return 0, 0
    try:
        import ast

        parsed = ast.literal_eval(raw)
        if isinstance(parsed, (list, tuple)) and len(parsed) >= 2:
            return int(parsed[0]), int(parsed[1])
        if isinstance(parsed, (list, tuple)) and len(parsed) == 1:
            # Old/odd export with just K — assume the standard (x, y, vis).
            return int(parsed[0]), 3
    except (ValueError, SyntaxError, TypeError) as exc:
        logger.warning("Could not parse ONNX 'kpt_shape' metadata %r: %s", raw, exc)
    return 0, 0


def _e2e_class_count_mismatch(feat_dim: int, class_names: dict[int, str]) -> bool:
    """True when ``feat_dim`` cannot be an anchor head for ``class_names``."""
    return bool(class_names) and (4 + len(class_names)) != feat_dim


def _e2e_col5_looks_like_class_ids(preds: np.ndarray) -> bool:
    """Column 5 is an integer class id, not a 2-class anchor probability."""
    col5 = preds[:, 5]
    if col5.size == 0:
        return False
    is_int = bool(np.all(np.equal(np.mod(col5, 1.0), 0.0)))
    non_negative = bool(np.all(col5 >= 0))
    has_class_above_one = bool(np.any(col5 > 1.5))
    return is_int and non_negative and has_class_above_one


def _is_e2e_layout(
    preds: np.ndarray,
    class_names: dict[int, str],
    *,
    num_keypoints: int = 0,
    kp_dim: int = 3,
) -> bool:
    """Detect YOLO26 / YOLOv10 NMS-free output.

    The end-to-end one-to-one head emits ``[x1, y1, x2, y2, conf, class_id]``
    per detection, capped at ``max_det`` (300 in Ultralytics' default
    export).  Task variants append trailing columns:

    * **Segmentation** — ``(N, 6 + nm)`` (default ``nm=32`` → ``feat_dim=38``)
    * **OBB** — ``(N, 7)``
    * **Pose** — ``(N, 57)``

    Plain detection stays at ``(N, 6)``.  That shape collides with a
    YOLOv8 anchor output that happens to have exactly two classes; we
    disambiguate using class-count mismatch and a column-5 data check.

    Seg/OBB/pose e2e tensors are distinguished from anchor grids by row
    count: e2e exports have ``N <= max_det`` while anchor heads emit
    thousands of rows (≈8400 at 640×640).
    """
    if preds.ndim != 2:
        return False

    feat_dim = preds.shape[1]
    n_rows = preds.shape[0]

    # Anchor pose exports: ``feat_dim = 4 + num_classes + K*kp_dim``.
    if num_keypoints > 0 and kp_dim > 0:
        n_classes = len(class_names) if class_names else 1
        anchor_pose_dim = 4 + max(1, n_classes) + num_keypoints * kp_dim
        if feat_dim == anchor_pose_dim:
            return False

    # Seg / OBB / pose e2e — feat_dim > 6, bounded row count.
    if feat_dim > _E2E_DETECT_FEAT_DIM:
        if n_rows > _E2E_MAX_DET_ROWS:
            return False
        if feat_dim in (_E2E_OBB_FEAT_DIM, _E2E_POSE_FEAT_DIM):
            return True
        nm = feat_dim - _E2E_DETECT_FEAT_DIM
        if not (1 <= nm <= _E2E_MAX_MASK_COEFFS):
            return False
        if _e2e_class_count_mismatch(feat_dim, class_names):
            return True
        if _e2e_col5_looks_like_class_ids(preds):
            return True
        # Bounded-row ``(N, 6+nm)`` is seg e2e (e.g. YOLOE-26 prompt-free
        # warm-up on a zero frame has no class id > 1 yet).
        return True

    if feat_dim != _E2E_DETECT_FEAT_DIM:
        return False

    if _e2e_class_count_mismatch(feat_dim, class_names):
        return True
    return _e2e_col5_looks_like_class_ids(preds)


def _postprocess_e2e(
    preds: np.ndarray,
    *,
    confidence: float,
    classes: list[str] | None,
    class_names: dict[int, str],
    img_w: int,
    img_h: int,
    input_shape: list[Any],
) -> list[Detection]:
    """Parse YOLO26 / YOLOv10 NMS-free output.

    Each row begins with ``[x1, y1, x2, y2, conf, class_id]`` in model-input
    coordinates.  Segmentation, pose, and OBB exports append task-specific
    columns that this routine ignores (boxes and labels only for now).

    Suppression is already applied by the model's one-to-one head, so the
    only work here is the confidence filter (which also removes zero-padded
    slots up to ``max_det``), coordinate rescaling, and label lookup.
    """
    if preds.size == 0:
        return []

    x1 = preds[:, 0].astype(np.float32, copy=False)
    y1 = preds[:, 1].astype(np.float32, copy=False)
    x2 = preds[:, 2].astype(np.float32, copy=False)
    y2 = preds[:, 3].astype(np.float32, copy=False)
    conf = preds[:, 4].astype(np.float32, copy=False)
    class_ids = preds[:, 5].astype(np.int64)

    mask = conf >= confidence
    if not np.any(mask):
        return []

    x1, y1, x2, y2 = x1[mask], y1[mask], x2[mask], y2[mask]
    conf = conf[mask]
    class_ids = class_ids[mask]

    static_h = (
        input_shape[2]
        if len(input_shape) >= 4
        and isinstance(input_shape[2], int)
        and input_shape[2] > 0
        else None
    )
    static_w = (
        input_shape[3]
        if len(input_shape) >= 4
        and isinstance(input_shape[3], int)
        and input_shape[3] > 0
        else None
    )
    if static_h is not None and static_w is not None and img_w > 0 and img_h > 0:
        sx = img_w / static_w
        sy = img_h / static_h
        x1, x2 = x1 * sx, x2 * sx
        y1, y2 = y1 * sy, y2 * sy

    frame_area = img_w * img_h if img_w > 0 and img_h > 0 else 1

    detections: list[Detection] = []
    for i in range(len(x1)):
        label = class_names.get(int(class_ids[i]), str(int(class_ids[i])))
        if classes and label not in classes:
            continue
        bbox = BoundingBox(
            x1=float(x1[i]),
            y1=float(y1[i]),
            x2=float(x2[i]),
            y2=float(y2[i]),
        )
        detections.append(
            Detection(
                label=label,
                confidence=float(conf[i]),
                bbox=bbox,
                area_ratio=bbox.area / frame_area if frame_area else 0.0,
            )
        )
    return detections


def _nms_per_class(
    x1: np.ndarray,
    y1: np.ndarray,
    x2: np.ndarray,
    y2: np.ndarray,
    scores: np.ndarray,
    class_ids: np.ndarray,
    *,
    iou_threshold: float,
) -> np.ndarray:
    """Per-class greedy non-max suppression in pure NumPy.

    Returns the indices (into the input arrays) of the boxes that survive
    suppression, ordered by descending score.  "Per-class" means boxes
    of different classes never suppress each other — this matches
    Ultralytics' default and prevents a high-confidence ``person`` box
    from eating an overlapping ``handbag`` detection.

    Standard greedy NMS:
      1. Sort candidates by descending score.
      2. Take the highest-scoring box, mark it "kept".
      3. Drop every remaining box of the same class whose IoU with the
         kept box is ``>= iou_threshold``.
      4. Repeat with the next surviving box.

    Pure NumPy keeps the runtime free of torch / torchvision; for the
    typical post-confidence-threshold count (a few hundred boxes) this
    is plenty fast.
    """
    if len(x1) == 0:
        return np.empty(0, dtype=np.int64)

    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    keep: list[int] = []

    for cls in np.unique(class_ids):
        cls_idx = np.where(class_ids == cls)[0]
        if len(cls_idx) == 1:
            keep.append(int(cls_idx[0]))
            continue

        order = cls_idx[np.argsort(-scores[cls_idx])]
        while len(order) > 0:
            i = int(order[0])
            keep.append(i)
            if len(order) == 1:
                break

            rest = order[1:]
            xx1 = np.maximum(x1[i], x1[rest])
            yy1 = np.maximum(y1[i], y1[rest])
            xx2 = np.minimum(x2[i], x2[rest])
            yy2 = np.minimum(y2[i], y2[rest])

            inter_w = np.maximum(0.0, xx2 - xx1)
            inter_h = np.maximum(0.0, yy2 - yy1)
            inter = inter_w * inter_h

            union = areas[i] + areas[rest] - inter
            iou = np.where(union > 0, inter / union, 0.0)

            order = rest[iou < iou_threshold]

    keep.sort(key=lambda i: -float(scores[i]))
    return np.asarray(keep, dtype=np.int64)


def _preprocess(input_data: Any, input_shape: list[Any]) -> np.ndarray:
    """Convert an image (HWC uint8) to the NCHW float32 tensor ONNX expects."""
    img = np.asarray(input_data)
    if img.ndim == 2:
        img = np.stack([img] * 3, axis=-1)

    target_h = input_shape[2] if len(input_shape) >= 4 else img.shape[0]
    target_w = input_shape[3] if len(input_shape) >= 4 else img.shape[1]

    if isinstance(target_h, int) and isinstance(target_w, int):
        if img.shape[0] != target_h or img.shape[1] != target_w:
            try:
                import cv2

                img = cv2.resize(img, (target_w, target_h))
            except ImportError:
                from PIL import Image

                pil = Image.fromarray(img).resize((target_w, target_h))
                img = np.asarray(pil)

    tensor = img.astype(np.float32) / 255.0
    tensor = tensor.transpose(2, 0, 1)  # HWC -> CHW
    tensor = np.expand_dims(tensor, 0)  # add batch dim
    return np.ascontiguousarray(tensor)


def _postprocess(
    raw_output: np.ndarray,
    *,
    confidence: float,
    classes: list[str] | None,
    class_names: dict[int, str],
    img_w: int,
    img_h: int,
    input_shape: list[Any],
    num_keypoints: int = 0,
    kp_dim: int = 3,
    iou: float = 0.7,
) -> list[Detection]:
    """Parse YOLO-style ONNX output into ``Detection`` objects.

    Handles two output layouts:

    1. Anchor / one-to-many head — ``[1, 4+num_classes, num_anchors]``
       (or its ``[1, num_anchors, 4+num_classes]`` transpose) produced
       by classic Ultralytics ONNX exports (YOLOv5 → YOLO11, plus
       YOLO26 exported with ``end2end=False``).  Each row encodes
       ``cx, cy, w, h`` plus per-class scores; YOLO emits one
       prediction per anchor (≈8400 at 640x640), so per-class NMS is
       applied here with a default IoU threshold of ``0.7``
       (Ultralytics' :py:meth:`YOLO.predict` default).  Pass
       ``iou=1.0`` to keep every surviving anchor.

    2. End-to-end / one-to-one head — ``[1, max_det, 6 (+ extras)]`` with
       rows starting ``[x1, y1, x2, y2, conf, class_id]``, emitted by
       YOLO26's default export and by YOLOv10.  Segmentation appends
       ``nm`` mask coefficients (default 32 → ``feat_dim=38``); pose
       and OBB append keypoints or an angle.  The model itself folds
       NMS into the graph, so this branch only filters by confidence,
       rescales coordinates, and looks up labels (mask/keypoint columns
       are ignored until dedicated decoders land).  ``iou`` is ignored
       (no NMS to run).

    Pose models extend layout 1 with ``K * kp_dim`` keypoint values
    per detection after the class scores; layout becomes
    ``[1, 4 + num_classes + kp_dim*K, num_anchors]``. Standard
    exports use ``kp_dim=3`` (``x, y, visibility``); some variants
    drop the visibility column (``kp_dim=2``). Pass ``num_keypoints=K``
    to enable parsing on the anchor path.
    """
    preds = raw_output[0]  # drop batch dim

    # Ultralytics ONNX exports use [4+C, N] layout; transpose to [N, 4+C].
    # Transpose when the feature dim (4+C, always >= 5) is on axis 0:
    #   - shape[0] < shape[1]: common case (e.g. 84 features, 8400 dets)
    #   - shape[1] < 5: second dim is too small to be the feature dim
    if preds.ndim == 2 and (preds.shape[0] < preds.shape[1] or preds.shape[1] < 5):
        preds = preds.T  # -> [N, 4+C]

    if preds.ndim != 2 or preds.shape[1] < 5:
        return []

    # YOLO26 / YOLOv10 end-to-end head.  Leading six columns are always
    # ``(x1, y1, x2, y2, conf, cls)``; seg/pose/OBB append extra fields.
    if _is_e2e_layout(preds, class_names, num_keypoints=num_keypoints, kp_dim=kp_dim):
        return _postprocess_e2e(
            preds,
            confidence=confidence,
            classes=classes,
            class_names=class_names,
            img_w=img_w,
            img_h=img_h,
            input_shape=input_shape,
        )

    feat_dim = preds.shape[1]
    # Pose models have known keypoint count; remaining columns are class scores.
    if num_keypoints > 0 and kp_dim > 0:
        kp_width = num_keypoints * kp_dim
        n_classes = max(1, feat_dim - 4 - kp_width)
    else:
        # Use class_names length when present (most accurate); else assume all
        # trailing columns are class scores (legacy detection-only behaviour).
        n_classes = len(class_names) if class_names else feat_dim - 4
        n_classes = max(1, min(n_classes, feat_dim - 4))

    cx, cy, w, h = preds[:, 0], preds[:, 1], preds[:, 2], preds[:, 3]
    class_scores = preds[:, 4 : 4 + n_classes]

    class_ids = np.argmax(class_scores, axis=1)
    max_scores = class_scores[np.arange(len(class_ids)), class_ids]

    mask = max_scores >= confidence
    if not np.any(mask):
        return []

    cx, cy, w, h = cx[mask], cy[mask], w[mask], h[mask]
    class_ids = class_ids[mask]
    max_scores = max_scores[mask]

    keypoints_per_det: np.ndarray | None = None
    if (
        num_keypoints > 0
        and kp_dim > 0
        and feat_dim >= 4 + n_classes + num_keypoints * kp_dim
    ):
        kp_flat = preds[:, 4 + n_classes : 4 + n_classes + num_keypoints * kp_dim]
        kp_flat = kp_flat[mask]
        # Reshape to (N, K, kp_dim). Last axis is (x, y[, visibility]).
        keypoints_per_det = kp_flat.reshape(-1, num_keypoints, kp_dim)

    x1 = cx - w / 2
    y1 = cy - h / 2
    x2 = cx + w / 2
    y2 = cy + h / 2

    # Per-class non-max suppression. Done after the confidence filter so
    # we only sort the few hundred candidates that crossed the threshold,
    # not all 8400 anchors.  ``iou >= 1.0`` is the documented escape
    # hatch — it short-circuits the suppression and returns every
    # surviving anchor (useful for callers that want raw output to feed
    # into a custom tracker / NMS variant).
    if iou < 1.0 and len(x1) > 1:
        keep = _nms_per_class(x1, y1, x2, y2, max_scores, class_ids, iou_threshold=iou)
        if len(keep) != len(x1):
            x1, y1, x2, y2 = x1[keep], y1[keep], x2[keep], y2[keep]
            class_ids = class_ids[keep]
            max_scores = max_scores[keep]
            if keypoints_per_det is not None:
                keypoints_per_det = keypoints_per_det[keep]

    # Scale from model input size back to original image size. Dynamic-axis
    # exports declare ``input_shape = [None, 3, None, None]``: in that case
    # ``_preprocess`` skipped its resize and fed the model the raw image, so
    # there is nothing to scale and we must keep sx=sy=1.0. Falling back to
    # ``model_w/h = 1`` here would have produced nonsense (sx = img_w / 1).
    static_h = (
        input_shape[2]
        if len(input_shape) >= 4
        and isinstance(input_shape[2], int)
        and input_shape[2] > 0
        else None
    )
    static_w = (
        input_shape[3]
        if len(input_shape) >= 4
        and isinstance(input_shape[3], int)
        and input_shape[3] > 0
        else None
    )
    if static_h is not None and static_w is not None and img_w > 0 and img_h > 0:
        sx = img_w / static_w
        sy = img_h / static_h
        x1, x2 = x1 * sx, x2 * sx
        y1, y2 = y1 * sy, y2 * sy
        if keypoints_per_det is not None:
            keypoints_per_det = keypoints_per_det.copy()
            keypoints_per_det[..., 0] *= sx
            keypoints_per_det[..., 1] *= sy

    frame_area = img_w * img_h if img_w > 0 and img_h > 0 else 1

    detections: list[Detection] = []
    for i in range(len(x1)):
        label = class_names.get(int(class_ids[i]), str(int(class_ids[i])))
        if classes and label not in classes:
            continue
        bbox = BoundingBox(
            x1=float(x1[i]),
            y1=float(y1[i]),
            x2=float(x2[i]),
            y2=float(y2[i]),
        )
        kps = keypoints_per_det[i] if keypoints_per_det is not None else None
        detections.append(
            Detection(
                label=label,
                confidence=float(max_scores[i]),
                bbox=bbox,
                area_ratio=bbox.area / frame_area if frame_area else 0.0,
                keypoints=kps,
            )
        )
    return detections
