"""Tests for cyberwave.models.runtimes.onnxruntime_rt — ONNX Runtime backend."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from cyberwave.models.runtimes.onnxruntime_rt import (
    OnnxRuntime,
    _is_e2e_layout,
    _nms_per_class,
    _parse_kpt_shape,
    _postprocess,
)
from cyberwave.models.types import PredictionResult
from tests.test_runtime_conformance import RuntimeConformanceMixin


class TestOnnxRuntimeConformance(RuntimeConformanceMixin):
    runtime_class = OnnxRuntime


class TestOnnxRuntimeIsAvailable:
    def test_available_when_installed(self):
        mock_ort = MagicMock()
        with patch.dict("sys.modules", {"onnxruntime": mock_ort}):
            assert OnnxRuntime().is_available() is True

    def test_unavailable_when_missing(self):
        with patch.dict("sys.modules", {"onnxruntime": None}):
            assert OnnxRuntime().is_available() is False


class TestOnnxRuntimeLoad:
    def test_load_creates_session_with_cpu(self):
        mock_ort = MagicMock()
        with patch.dict("sys.modules", {"onnxruntime": mock_ort}):
            rt = OnnxRuntime()
            rt.load("/path/model.onnx", device="cpu")
            mock_ort.InferenceSession.assert_called_once_with(
                "/path/model.onnx",
                providers=["CPUExecutionProvider"],
            )

    def test_load_creates_session_with_cuda(self):
        mock_ort = MagicMock()
        with patch.dict("sys.modules", {"onnxruntime": mock_ort}):
            rt = OnnxRuntime()
            rt.load("/path/model.onnx", device="cuda:0")
            mock_ort.InferenceSession.assert_called_once_with(
                "/path/model.onnx",
                providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
            )


class TestOnnxRuntimePredict:
    def _make_session(self, *, output: np.ndarray, class_names: str = ""):
        session = MagicMock()
        session.get_inputs.return_value = [
            MagicMock(name="images", shape=[1, 3, 640, 640]),
        ]
        session.get_inputs.return_value[0].name = "images"
        meta = MagicMock()
        meta.custom_metadata_map = {"names": class_names} if class_names else {}
        session.get_modelmeta.return_value = meta
        session.run.return_value = [output]
        return session

    def test_predict_returns_prediction_result(self):
        # [1, 4+2classes, 3detections] — Ultralytics ONNX layout
        # After transpose: det0=(cat 0.9), det1=(dog 0.7), det2=(cat 0.8)
        raw = np.array(
            [
                [
                    [320, 320, 320],  # cx
                    [320, 320, 320],  # cy
                    [100, 50, 200],  # w
                    [100, 50, 200],  # h
                    [0.9, 0.3, 0.8],  # class0 score
                    [0.1, 0.7, 0.2],  # class1 score
                ]
            ],
            dtype=np.float32,
        )
        session = self._make_session(
            output=raw,
            class_names="{0: 'cat', 1: 'dog'}",
        )
        img = np.zeros((640, 640, 3), dtype=np.uint8)
        rt = OnnxRuntime()
        result = rt.predict(session, img, confidence=0.5)

        assert isinstance(result, PredictionResult)
        assert len(result.detections) == 3
        labels = {d.label for d in result.detections}
        assert labels == {"cat", "dog"}

    def test_predict_filters_by_confidence(self):
        raw = np.array(
            [
                [
                    [320],  # cx
                    [320],  # cy
                    [100],  # w
                    [100],  # h
                    [0.3],  # class0 score (below threshold)
                    [0.1],  # class1 score
                ]
            ],
            dtype=np.float32,
        )
        session = self._make_session(output=raw)
        img = np.zeros((640, 640, 3), dtype=np.uint8)
        rt = OnnxRuntime()
        result = rt.predict(session, img, confidence=0.5)
        assert len(result.detections) == 0

    def test_predict_filters_by_class(self):
        raw = np.array(
            [
                [
                    [320],
                    [320],
                    [100],
                    [100],
                    [0.9],
                    [0.1],
                ]
            ],
            dtype=np.float32,
        )
        session = self._make_session(
            output=raw,
            class_names="{0: 'cat', 1: 'dog'}",
        )
        img = np.zeros((640, 640, 3), dtype=np.uint8)
        rt = OnnxRuntime()
        result = rt.predict(session, img, confidence=0.5, classes=["dog"])
        assert len(result.detections) == 0


class TestOnnxPostprocess:
    def test_empty_when_no_detections_above_threshold(self):
        raw = np.zeros((1, 6, 0), dtype=np.float32)
        result = _postprocess(
            raw,
            confidence=0.5,
            classes=None,
            class_names={},
            img_w=640,
            img_h=640,
            input_shape=[1, 3, 640, 640],
        )
        assert result == []

    def test_returns_detections_for_valid_output(self):
        # Single detection, 2 classes, [1, 4+2, 1] layout
        raw = np.array(
            [
                [
                    [320],
                    [320],
                    [100],
                    [100],
                    [0.85],
                    [0.15],
                ]
            ],
            dtype=np.float32,
        )
        result = _postprocess(
            raw,
            confidence=0.5,
            classes=None,
            class_names={0: "person", 1: "car"},
            img_w=640,
            img_h=640,
            input_shape=[1, 3, 640, 640],
        )
        assert len(result) == 1
        assert result[0].label == "person"
        assert result[0].confidence == pytest.approx(0.85)


class TestOnnxPostprocessPose:
    """Pose-model output: ``[1, 4 + 1 + K*3, N]`` where K=17 for COCO pose."""

    def _build_pose_output(
        self, *, num_keypoints: int = 17, score: float = 0.9
    ) -> np.ndarray:
        # One detection. cx,cy,w,h,person_score, then K*(x,y,vis).
        feat = 4 + 1 + num_keypoints * 3
        col = np.zeros((feat, 1), dtype=np.float32)
        col[0, 0] = 320  # cx
        col[1, 0] = 320  # cy
        col[2, 0] = 200  # w
        col[3, 0] = 400  # h
        col[4, 0] = score  # person score
        # Fill keypoints with a recognisable pattern: x=10*i, y=20*i, vis=0.5
        for k in range(num_keypoints):
            col[5 + k * 3, 0] = 10 * k
            col[5 + k * 3 + 1, 0] = 20 * k
            col[5 + k * 3 + 2, 0] = 0.5
        return col[np.newaxis, :, :]  # [1, feat, 1]

    def test_pose_layout_populates_keypoints(self):
        raw = self._build_pose_output(num_keypoints=17)
        result = _postprocess(
            raw,
            confidence=0.5,
            classes=None,
            class_names={0: "person"},
            img_w=640,
            img_h=640,
            input_shape=[1, 3, 640, 640],
            num_keypoints=17,
        )
        assert len(result) == 1
        det = result[0]
        assert det.label == "person"
        assert det.keypoints is not None
        assert det.keypoints.shape == (17, 3)
        # Sanity check the recognisable pattern.
        assert det.keypoints[5, 0] == pytest.approx(50.0)  # x = 10*5
        assert det.keypoints[5, 1] == pytest.approx(100.0)  # y = 20*5
        assert det.keypoints[5, 2] == pytest.approx(0.5)  # visibility

    def test_pose_keypoints_scaled_to_original_image(self):
        raw = self._build_pose_output(num_keypoints=17)
        # Half-height image (640 -> 320 in y), full width.
        result = _postprocess(
            raw,
            confidence=0.5,
            classes=None,
            class_names={0: "person"},
            img_w=640,
            img_h=320,
            input_shape=[1, 3, 640, 640],
            num_keypoints=17,
        )
        det = result[0]
        # x unscaled (sx=1.0), y scaled by 0.5 (sy=320/640).
        assert det.keypoints[5, 0] == pytest.approx(50.0)
        assert det.keypoints[5, 1] == pytest.approx(50.0)  # 100 * 0.5
        # Visibility is unchanged.
        assert det.keypoints[5, 2] == pytest.approx(0.5)

    def test_detection_layout_has_no_keypoints(self):
        raw = np.array(
            [[[320], [320], [100], [100], [0.85], [0.15]]],
            dtype=np.float32,
        )
        result = _postprocess(
            raw,
            confidence=0.5,
            classes=None,
            class_names={0: "person", 1: "car"},
            img_w=640,
            img_h=640,
            input_shape=[1, 3, 640, 640],
            num_keypoints=0,
        )
        assert len(result) == 1
        assert result[0].keypoints is None

    def test_pose_filters_by_confidence(self):
        raw = self._build_pose_output(num_keypoints=17, score=0.3)
        result = _postprocess(
            raw,
            confidence=0.5,
            classes=None,
            class_names={0: "person"},
            img_w=640,
            img_h=640,
            input_shape=[1, 3, 640, 640],
            num_keypoints=17,
        )
        assert result == []


class TestParseKptShape:
    def test_returns_zero_when_metadata_missing(self):
        meta = MagicMock()
        meta.custom_metadata_map = {}
        assert _parse_kpt_shape(meta) == (0, 0)

    def test_parses_list_literal(self):
        meta = MagicMock()
        meta.custom_metadata_map = {"kpt_shape": "[17, 3]"}
        assert _parse_kpt_shape(meta) == (17, 3)

    def test_parses_tuple_literal(self):
        meta = MagicMock()
        meta.custom_metadata_map = {"kpt_shape": "(11, 3)"}
        assert _parse_kpt_shape(meta) == (11, 3)

    def test_parses_visibility_less_export(self):
        """Some exports drop the visibility column (``[K, 2]``)."""
        meta = MagicMock()
        meta.custom_metadata_map = {"kpt_shape": "[17, 2]"}
        assert _parse_kpt_shape(meta) == (17, 2)

    def test_returns_zero_on_malformed(self):
        meta = MagicMock()
        meta.custom_metadata_map = {"kpt_shape": "garbage"}
        assert _parse_kpt_shape(meta) == (0, 0)


class TestPostprocessDynamicAxes:
    """Dynamic-axis exports declare ``input_shape = [None, 3, None, None]``;
    bbox / keypoint scaling MUST NOT divide by 1 in that case (which would
    blow coordinates up by ``img_w`` / ``img_h``).
    """

    def test_dynamic_input_shape_skips_scaling(self):
        # Single detection at cx=200, cy=300 in a 640x480 frame the ONNX
        # session was fed at native resolution (dynamic axes).
        raw = np.array(
            [[[200], [300], [40], [60], [0.9], [0.1]]],
            dtype=np.float32,
        )
        result = _postprocess(
            raw,
            confidence=0.5,
            classes=None,
            class_names={0: "person", 1: "car"},
            img_w=640,
            img_h=480,
            input_shape=[None, 3, None, None],
        )
        assert len(result) == 1
        # Coords stay in input-space (model and image are the same here).
        assert result[0].bbox.x1 == pytest.approx(180.0)
        assert result[0].bbox.x2 == pytest.approx(220.0)
        assert result[0].bbox.y1 == pytest.approx(270.0)
        assert result[0].bbox.y2 == pytest.approx(330.0)


class TestPostprocessVisibilityLessKeypoints:
    """``kpt_shape = [K, 2]`` — no visibility column."""

    def test_kp_dim_2_returns_xy_only(self):
        num_keypoints = 17
        kp_dim = 2
        feat = 4 + 1 + num_keypoints * kp_dim
        col = np.zeros((feat, 1), dtype=np.float32)
        col[0, 0] = 320  # cx
        col[1, 0] = 320  # cy
        col[2, 0] = 200
        col[3, 0] = 400
        col[4, 0] = 0.9
        for k in range(num_keypoints):
            col[5 + k * 2, 0] = 10 * k
            col[5 + k * 2 + 1, 0] = 20 * k
        raw = col[np.newaxis, :, :]

        result = _postprocess(
            raw,
            confidence=0.5,
            classes=None,
            class_names={0: "person"},
            img_w=640,
            img_h=640,
            input_shape=[1, 3, 640, 640],
            num_keypoints=17,
            kp_dim=2,
        )
        assert len(result) == 1
        assert result[0].keypoints is not None
        assert result[0].keypoints.shape == (17, 2)
        assert result[0].keypoints[5, 0] == pytest.approx(50.0)
        assert result[0].keypoints[5, 1] == pytest.approx(100.0)


class TestPostprocessNMS:
    """YOLO ONNX exports emit ~8400 anchor predictions; without NMS each
    real object becomes a cluster of overlapping boxes around the same
    location.  The user-visible symptom that motivated this layer:
    swapping ``yolov8s.pt`` for ``yolov8s.onnx`` produced overlapping
    bounding boxes on the WebRTC overlay because the ``.pt`` Ultralytics
    path applied NMS internally while the raw onnxruntime adapter did
    not.
    """

    @staticmethod
    def _cluster_around(
        cx: float, cy: float, w: float, h: float, scores: list[float], cls_id: int = 0
    ) -> np.ndarray:
        """Build a [1, 4+1, N] tensor of N near-identical boxes for one class.

        All boxes share the same centre/size; only the per-anchor
        confidence varies.  This mimics what YOLO does: many anchors
        light up around a real object, all with very high IoU between
        each other.
        """
        n = len(scores)
        feat = np.zeros((4 + 1, n), dtype=np.float32)
        feat[0] = cx
        feat[1] = cy
        feat[2] = w
        feat[3] = h
        feat[4 + cls_id] = np.asarray(scores, dtype=np.float32)
        return feat[np.newaxis, :, :]

    def test_clustered_anchors_collapse_to_single_detection(self):
        # 6 near-identical "person" boxes around (320, 320) — IoU between
        # any two of them is ≈1.0, so NMS should pick the highest-scoring
        # one and suppress the other 5.  N=6 keeps the (feat=5, N=6)
        # tensor non-square so ``_postprocess``'s auto-transpose does
        # the right thing.
        raw = self._cluster_around(
            cx=320,
            cy=320,
            w=100,
            h=200,
            scores=[0.92, 0.88, 0.85, 0.81, 0.77, 0.72],
        )
        result = _postprocess(
            raw,
            confidence=0.5,
            classes=None,
            class_names={0: "person"},
            img_w=640,
            img_h=640,
            input_shape=[1, 3, 640, 640],
        )
        assert len(result) == 1
        assert result[0].label == "person"
        # Highest-scoring anchor wins.
        assert result[0].confidence == pytest.approx(0.92)

    def test_per_class_nms_does_not_suppress_overlapping_other_class(self):
        # Same box, two classes — a high-confidence person at (320,320)
        # and a slightly lower-confidence handbag at the same spot.
        # Per-class NMS must keep both.
        cx, cy, w, h = 320.0, 320.0, 100.0, 100.0
        feat = np.zeros((4 + 2, 2), dtype=np.float32)
        feat[0] = cx
        feat[1] = cy
        feat[2] = w
        feat[3] = h
        # Anchor 0: person 0.95 / handbag 0.0
        # Anchor 1: person 0.0  / handbag 0.85
        feat[4, 0] = 0.95
        feat[5, 1] = 0.85
        raw = feat[np.newaxis, :, :]

        result = _postprocess(
            raw,
            confidence=0.5,
            classes=None,
            class_names={0: "person", 1: "handbag"},
            img_w=640,
            img_h=640,
            input_shape=[1, 3, 640, 640],
        )
        labels = sorted(d.label for d in result)
        assert labels == ["handbag", "person"]

    def test_iou_one_disables_nms(self):
        # Same clustered input as above; with iou=1.0 the suppression
        # is short-circuited and every anchor crossing confidence
        # survives — the documented escape hatch for callers that want
        # raw output (custom tracker, ensemble, debugging).
        raw = self._cluster_around(
            cx=320,
            cy=320,
            w=100,
            h=200,
            scores=[0.92, 0.88, 0.85, 0.81, 0.77, 0.72],
        )
        result = _postprocess(
            raw,
            confidence=0.5,
            classes=None,
            class_names={0: "person"},
            img_w=640,
            img_h=640,
            input_shape=[1, 3, 640, 640],
            iou=1.0,
        )
        assert len(result) == 6

    def test_disjoint_boxes_all_kept(self):
        # Three boxes far apart; IoU between any pair is 0, so NMS
        # mustn't suppress anything regardless of how strict iou is.
        feat = np.zeros((4 + 1, 3), dtype=np.float32)
        feat[0] = np.array([100, 320, 540], dtype=np.float32)  # cx
        feat[1] = np.array([100, 320, 540], dtype=np.float32)  # cy
        feat[2] = 50  # w
        feat[3] = 50  # h
        feat[4] = np.array([0.9, 0.8, 0.7], dtype=np.float32)
        raw = feat[np.newaxis, :, :]

        result = _postprocess(
            raw,
            confidence=0.5,
            classes=None,
            class_names={0: "person"},
            img_w=640,
            img_h=640,
            input_shape=[1, 3, 640, 640],
            iou=0.5,
        )
        assert len(result) == 3

    def test_keypoints_stay_aligned_after_nms(self):
        # Two near-identical pose detections (IoU≈1.0).  NMS keeps the
        # higher-confidence one; the surviving keypoints must be the
        # ones that were originally attached to that anchor — not a
        # mismatched row from the suppressed anchor.
        num_keypoints = 17
        feat_dim = 4 + 1 + num_keypoints * 3
        feat = np.zeros((feat_dim, 2), dtype=np.float32)
        feat[0] = 320  # cx
        feat[1] = 320  # cy
        feat[2] = 200  # w
        feat[3] = 400  # h
        feat[4] = np.array([0.95, 0.85], dtype=np.float32)  # person score
        # Anchor 0 (winner) has keypoint x = 11*k for distinguishability;
        # anchor 1 (loser) has keypoint x = 99*k.
        for k in range(num_keypoints):
            feat[5 + k * 3, 0] = 11 * k
            feat[5 + k * 3 + 1, 0] = 22 * k
            feat[5 + k * 3 + 2, 0] = 0.9
            feat[5 + k * 3, 1] = 99 * k
            feat[5 + k * 3 + 1, 1] = 88 * k
            feat[5 + k * 3 + 2, 1] = 0.1
        raw = feat[np.newaxis, :, :]

        result = _postprocess(
            raw,
            confidence=0.5,
            classes=None,
            class_names={0: "person"},
            img_w=640,
            img_h=640,
            input_shape=[1, 3, 640, 640],
            num_keypoints=17,
        )
        assert len(result) == 1
        det = result[0]
        assert det.confidence == pytest.approx(0.95)
        # Must be the winner's pattern (11*k, 22*k, 0.9), not the loser's.
        assert det.keypoints[5, 0] == pytest.approx(55.0)  # 11 * 5
        assert det.keypoints[5, 1] == pytest.approx(110.0)  # 22 * 5
        assert det.keypoints[5, 2] == pytest.approx(0.9)


class TestNMSPerClass:
    """Direct unit tests for ``_nms_per_class`` — the IoU math itself."""

    def test_empty_input_returns_empty_array(self):
        empty = np.empty(0, dtype=np.float32)
        keep = _nms_per_class(
            empty,
            empty,
            empty,
            empty,
            empty,
            empty.astype(np.int64),
            iou_threshold=0.7,
        )
        assert keep.shape == (0,)

    def test_single_box_kept(self):
        keep = _nms_per_class(
            np.array([10.0]),
            np.array([10.0]),
            np.array([20.0]),
            np.array([20.0]),
            np.array([0.9]),
            np.array([0]),
            iou_threshold=0.7,
        )
        assert keep.tolist() == [0]

    def test_returns_indices_sorted_by_descending_score(self):
        # Three disjoint boxes with shuffled scores; NMS keeps all three
        # but the returned indices should rank by score (high → low).
        x1 = np.array([0.0, 100.0, 200.0])
        y1 = np.array([0.0, 0.0, 0.0])
        x2 = np.array([50.0, 150.0, 250.0])
        y2 = np.array([50.0, 50.0, 50.0])
        scores = np.array([0.5, 0.9, 0.7])  # idx 1 highest, then 2, then 0
        class_ids = np.array([0, 0, 0])

        keep = _nms_per_class(x1, y1, x2, y2, scores, class_ids, iou_threshold=0.5)
        assert keep.tolist() == [1, 2, 0]

    def test_iou_above_threshold_suppresses(self):
        # Box A: (0,0,100,100), Box B: (10,10,110,110).
        # Intersection = 90*90 = 8100; union = 10000 + 10000 - 8100 = 11900.
        # IoU = 8100 / 11900 ≈ 0.68.
        x1 = np.array([0.0, 10.0])
        y1 = np.array([0.0, 10.0])
        x2 = np.array([100.0, 110.0])
        y2 = np.array([100.0, 110.0])
        scores = np.array([0.9, 0.8])
        class_ids = np.array([0, 0])

        # Threshold 0.5 → IoU 0.68 exceeds → suppress B.
        keep_strict = _nms_per_class(
            x1, y1, x2, y2, scores, class_ids, iou_threshold=0.5
        )
        assert keep_strict.tolist() == [0]

        # Threshold 0.7 → IoU 0.68 below → keep both.
        keep_loose = _nms_per_class(
            x1, y1, x2, y2, scores, class_ids, iou_threshold=0.7
        )
        assert sorted(keep_loose.tolist()) == [0, 1]


# COCO class id 74 is "book" — the value that surfaced as the original
# bug report ("confidence must be in [0, 1], got 74.0").  Using it in
# the fixture data keeps the connection between symptom and root cause
# obvious to anyone reading the test in the future.
_COCO_LIKE_NAMES = {i: f"cls{i}" for i in range(80)}


def _yolo26_e2e_output(
    rows: list[tuple[float, float, float, float, float, int]],
    *,
    max_det: int = 300,
    mask_coeffs: int = 0,
) -> np.ndarray:
    """Build a YOLO26-style ``(1, max_det, 6 [+ nm])`` end-to-end output tensor.

    ``rows`` is a list of ``(x1, y1, x2, y2, conf, class_id)`` tuples.
    Any slots beyond ``len(rows)`` are zero-padded — matching Ultralytics'
    behaviour when the one-to-one head emits fewer than ``max_det``
    real detections.  Set ``mask_coeffs=32`` for segmentation e2e
    exports (``feat_dim=38``).
    """
    feat_dim = 6 + mask_coeffs
    out = np.zeros((1, max_det, feat_dim), dtype=np.float32)
    for i, (x1, y1, x2, y2, conf, cls) in enumerate(rows):
        out[0, i, :6] = [x1, y1, x2, y2, conf, cls]
    return out


class TestIsE2ELayout:
    """Discriminator between YOLO26/YOLOv10 end-to-end and YOLOv8 anchor."""

    def test_wrong_shape_returns_false(self):
        # Anchor layout (transposed): (N, 84) for COCO. Not a candidate.
        preds = np.zeros((8400, 84), dtype=np.float32)
        assert _is_e2e_layout(preds, _COCO_LIKE_NAMES) is False

    def test_3d_returns_false(self):
        # _is_e2e_layout runs after _postprocess drops the batch dim and
        # normalises the transpose, so anything still 3-D is malformed.
        preds = np.zeros((1, 300, 6), dtype=np.float32)
        assert _is_e2e_layout(preds, _COCO_LIKE_NAMES) is False

    def test_coco_class_count_short_circuits_to_true(self):
        # 80 names + (N, 6) shape ⇒ unambiguous e2e.  Don't even need
        # to inspect data.
        preds = np.zeros((300, 6), dtype=np.float32)
        assert _is_e2e_layout(preds, _COCO_LIKE_NAMES) is True

    def test_two_class_anchor_output_rejected_by_data_check(self):
        # Synthetic YOLOv8 anchor output with exactly 2 classes — col 5
        # is a continuous class-1 probability.  Heuristic must not
        # misroute this through the e2e parser.
        preds = np.array(
            [[320.0, 320.0, 100.0, 100.0, 0.85, 0.15]],
            dtype=np.float32,
        )
        assert _is_e2e_layout(preds, {0: "cat", 1: "dog"}) is False

    def test_one_class_e2e_accepted_via_feat_dim_mismatch(self):
        # 1-class YOLOv8 anchor has feat_dim = 4 + 1 = 5, so a (N, 6)
        # array with exactly one embedded name can only be an e2e
        # export.  Signal 1 short-circuits without inspecting data.
        preds = np.array(
            [[10.0, 10.0, 50.0, 50.0, 0.9, 0.0]],
            dtype=np.float32,
        )
        assert _is_e2e_layout(preds, {0: "person"}) is True

    def test_unnamed_e2e_with_high_class_ids_accepted_via_data_check(self):
        # YOLO26 export missing ``names`` metadata.  Class ids 5 and 17
        # are integer-valued and > 1.5, which the data-check branch
        # uses to distinguish from a 2-class anchor probability column.
        preds = np.array(
            [
                [10.0, 10.0, 100.0, 100.0, 0.9, 5.0],
                [200.0, 200.0, 300.0, 300.0, 0.8, 17.0],
            ],
            dtype=np.float32,
        )
        assert _is_e2e_layout(preds, {}) is True

    def test_unnamed_e2e_with_only_binary_ids_is_ambiguous(self):
        # Documented limitation: an e2e output that only ever reports
        # class 0 or 1 (and has empty names metadata) is indistinguishable
        # from a 2-class anchor output by shape+data alone, so we fall
        # back to the safer anchor path.  Caller should re-export with
        # ``names`` embedded — signal 1 (feat-dim mismatch) then
        # decides correctly.
        preds = np.array(
            [[10.0, 10.0, 100.0, 100.0, 0.9, 1.0]],
            dtype=np.float32,
        )
        assert _is_e2e_layout(preds, {}) is False

    def test_negative_col5_rejected_by_data_check(self):
        # Defensive: a noisy column-5 with negative integers would
        # technically pass an ``is_integer`` check (np.mod handles
        # negatives Python-style), but real class ids are non-negative.
        # Stay on the safer anchor path.
        preds = np.array(
            [[10.0, 10.0, 100.0, 100.0, 0.9, -3.0]],
            dtype=np.float32,
        )
        assert _is_e2e_layout(preds, {}) is False

    def test_empty_rows_returns_false(self):
        preds = np.zeros((0, 6), dtype=np.float32)
        assert _is_e2e_layout(preds, {}) is False

    def test_seg_e2e_feat_dim_38_detected(self):
        # YOLOE-26 prompt-free seg ONNX: (300, 38) = 6 box fields + 32 mask coefs.
        preds = np.zeros((300, 38), dtype=np.float32)
        assert _is_e2e_layout(preds, {}) is True

    def test_seg_anchor_grid_with_same_feat_dim_rejected(self):
        # A 34-class anchor head can also be (8400, 38); row count disambiguates.
        preds = np.zeros((8400, 38), dtype=np.float32)
        assert _is_e2e_layout(preds, {}) is False

    def test_pose_e2e_feat_dim_57_detected(self):
        preds = np.zeros((300, 57), dtype=np.float32)
        assert _is_e2e_layout(preds, {}) is True

    def test_obb_e2e_feat_dim_7_detected(self):
        preds = np.zeros((300, 7), dtype=np.float32)
        assert _is_e2e_layout(preds, {}) is True

    def test_obb_e2e_parsed_without_value_error(self):
        raw = np.zeros((1, 300, 7), dtype=np.float32)
        raw[0, 0] = [10.0, 10.0, 50.0, 50.0, 0.9, 0.0, 0.25]  # + angle col

        result = _postprocess(
            raw,
            confidence=0.5,
            classes=None,
            class_names={0: "object"},
            img_w=640,
            img_h=640,
            input_shape=[1, 3, 640, 640],
        )

        assert len(result) == 1
        assert result[0].confidence == pytest.approx(0.9)


class TestPostprocessE2E:
    """End-to-end parsing of the YOLO26 / YOLOv10 ``(N, 6)`` layout.

    The original bug report — ``ValueError: confidence must be in
    [0, 1], got 74.0`` — was a column shift: the anchor parser read
    the class-id column as a confidence.  These tests pin the new
    branch so that regression can't recur.
    """

    def test_yoloe_seg_pf_output_parsed_without_value_error(self):
        # YOLOE-26 prompt-free seg e2e: (1, 300, 38).  Class id 4097 is the
        # value that surfaced as ``confidence must be in [0, 1], got 4097.0``
        # when the anchor parser read column 5 as a class score.
        raw = _yolo26_e2e_output(
            [(10.0, 10.0, 50.0, 50.0, 0.88, 4097)],
            mask_coeffs=32,
        )

        result = _postprocess(
            raw,
            confidence=0.5,
            classes=None,
            class_names={},
            img_w=640,
            img_h=640,
            input_shape=[1, 3, 640, 640],
        )

        assert len(result) == 1
        assert result[0].label == "4097"
        assert result[0].confidence == pytest.approx(0.88)

    def test_seg_e2e_all_zero_tensor_yields_no_detections(self):
        raw = np.zeros((1, 300, 38), dtype=np.float32)

        result = _postprocess(
            raw,
            confidence=0.5,
            classes=None,
            class_names={},
            img_w=640,
            img_h=640,
            input_shape=[1, 3, 640, 640],
        )

        assert result == []

    def test_yolo26_output_parsed_without_value_error(self):
        # Three real detections + zero-padded slots up to max_det.
        # Class id 74 is the exact value that fired the original
        # ``confidence must be in [0, 1], got 74.0``.
        raw = _yolo26_e2e_output(
            [
                (10.0, 10.0, 50.0, 50.0, 0.92, 0),  # cls0
                (100.0, 100.0, 200.0, 200.0, 0.85, 74),  # cls74
                (300.0, 300.0, 400.0, 400.0, 0.71, 17),  # cls17
            ]
        )

        result = _postprocess(
            raw,
            confidence=0.5,
            classes=None,
            class_names=_COCO_LIKE_NAMES,
            img_w=640,
            img_h=640,
            input_shape=[1, 3, 640, 640],
        )

        assert len(result) == 3
        labels = {d.label for d in result}
        assert labels == {"cls0", "cls74", "cls17"}
        # Confidences are read from column 4, not column 5.  This is the
        # specific invariant the original bug violated.
        assert all(0.0 <= d.confidence <= 1.0 for d in result)
        cls74 = next(d for d in result if d.label == "cls74")
        assert cls74.confidence == pytest.approx(0.85)

    def test_e2e_boxes_are_corner_coords_not_centre_size(self):
        # YOLO26 emits (x1, y1, x2, y2).  The anchor parser would have
        # treated those columns as (cx, cy, w, h) and computed
        # x1=cx-w/2, y1=cy-h/2 etc.  Pin the corner-coord interpretation.
        raw = _yolo26_e2e_output(
            [(100.0, 200.0, 300.0, 400.0, 0.9, 0)],
        )

        result = _postprocess(
            raw,
            confidence=0.5,
            classes=None,
            class_names=_COCO_LIKE_NAMES,
            img_w=640,
            img_h=640,
            input_shape=[1, 3, 640, 640],
        )

        det = result[0]
        assert det.bbox.x1 == pytest.approx(100.0)
        assert det.bbox.y1 == pytest.approx(200.0)
        assert det.bbox.x2 == pytest.approx(300.0)
        assert det.bbox.y2 == pytest.approx(400.0)

    def test_zero_padded_slots_filtered_out(self):
        # Two real detections, 298 zero-padded rows.  Confidence filter
        # must drop everything below 0.5 — including the zero-padded
        # tail — otherwise we'd emit 300 spurious ``cls0`` detections
        # at (0, 0, 0, 0).
        raw = _yolo26_e2e_output(
            [
                (10.0, 10.0, 50.0, 50.0, 0.9, 0),
                (100.0, 100.0, 200.0, 200.0, 0.8, 7),
            ]
        )

        result = _postprocess(
            raw,
            confidence=0.5,
            classes=None,
            class_names=_COCO_LIKE_NAMES,
            img_w=640,
            img_h=640,
            input_shape=[1, 3, 640, 640],
        )

        assert len(result) == 2

    def test_e2e_scales_to_image_dimensions(self):
        # 320×320 image fed into a 640×640 model → sx = sy = 0.5.
        # Box at (100, 200, 300, 400) in model space should land at
        # (50, 100, 150, 200) in image space.
        raw = _yolo26_e2e_output(
            [(100.0, 200.0, 300.0, 400.0, 0.9, 0)],
        )

        result = _postprocess(
            raw,
            confidence=0.5,
            classes=None,
            class_names=_COCO_LIKE_NAMES,
            img_w=320,
            img_h=320,
            input_shape=[1, 3, 640, 640],
        )

        det = result[0]
        assert det.bbox.x1 == pytest.approx(50.0)
        assert det.bbox.y1 == pytest.approx(100.0)
        assert det.bbox.x2 == pytest.approx(150.0)
        assert det.bbox.y2 == pytest.approx(200.0)

    def test_e2e_dynamic_axes_keep_native_coordinates(self):
        # Dynamic-axis exports declare input_shape=[None, 3, None, None];
        # we mustn't divide by 1 (which would explode coords by img_w/h).
        raw = _yolo26_e2e_output(
            [(100.0, 200.0, 300.0, 400.0, 0.9, 0)],
        )

        result = _postprocess(
            raw,
            confidence=0.5,
            classes=None,
            class_names=_COCO_LIKE_NAMES,
            img_w=640,
            img_h=480,
            input_shape=[None, 3, None, None],
        )

        det = result[0]
        # Coordinates stay in input space — same invariant the anchor
        # path holds for dynamic-axis YOLOv8 exports.
        assert det.bbox.x1 == pytest.approx(100.0)
        assert det.bbox.x2 == pytest.approx(300.0)

    def test_e2e_classes_filter(self):
        raw = _yolo26_e2e_output(
            [
                (10.0, 10.0, 50.0, 50.0, 0.9, 0),  # cls0
                (100.0, 100.0, 200.0, 200.0, 0.85, 74),  # cls74
            ]
        )

        result = _postprocess(
            raw,
            confidence=0.5,
            classes=["cls74"],
            class_names=_COCO_LIKE_NAMES,
            img_w=640,
            img_h=640,
            input_shape=[1, 3, 640, 640],
        )

        assert len(result) == 1
        assert result[0].label == "cls74"

    def test_e2e_confidence_filter(self):
        # Below-threshold detection (0.4) and zero-padded rows alike.
        raw = _yolo26_e2e_output(
            [(10.0, 10.0, 50.0, 50.0, 0.4, 0)],
        )

        result = _postprocess(
            raw,
            confidence=0.5,
            classes=None,
            class_names=_COCO_LIKE_NAMES,
            img_w=640,
            img_h=640,
            input_shape=[1, 3, 640, 640],
        )

        assert result == []

    def test_e2e_all_zero_tensor_yields_no_detections(self):
        # Frame with nothing in it — Ultralytics emits the full
        # ``max_det`` rows but every row is zero-padded.  The
        # confidence filter alone must drop every row; we must not
        # leak 300 spurious ``cls0`` detections at (0, 0, 0, 0).
        raw = np.zeros((1, 300, 6), dtype=np.float32)

        result = _postprocess(
            raw,
            confidence=0.5,
            classes=None,
            class_names=_COCO_LIKE_NAMES,
            img_w=640,
            img_h=640,
            input_shape=[1, 3, 640, 640],
        )

        assert result == []

    def test_e2e_transposed_layout_normalised(self):
        # If a hypothetical export emits ``(1, 6, 300)`` instead of
        # ``(1, 300, 6)``, the transpose at the top of _postprocess
        # rotates it back to ``(300, 6)`` and we still take the e2e
        # branch.  Guards us against a future Ultralytics export
        # quirk without needing a separate code path.
        canonical = _yolo26_e2e_output(
            [(10.0, 10.0, 50.0, 50.0, 0.9, 74)],
            max_det=300,
        )
        transposed = canonical.transpose(0, 2, 1)  # → (1, 6, 300)

        result = _postprocess(
            transposed,
            confidence=0.5,
            classes=None,
            class_names=_COCO_LIKE_NAMES,
            img_w=640,
            img_h=640,
            input_shape=[1, 3, 640, 640],
        )

        assert len(result) == 1
        assert result[0].label == "cls74"
        assert result[0].confidence == pytest.approx(0.9)

    def test_e2e_unknown_class_id_falls_back_to_stringified_int(self):
        # If the model emits a class id beyond the embedded ``names``
        # map (corrupt export, sparse class set, etc.), the runtime
        # must not crash — fall back to the integer label, mirroring
        # the anchor path's behaviour.
        raw = _yolo26_e2e_output(
            [(10.0, 10.0, 50.0, 50.0, 0.9, 999)],
        )

        result = _postprocess(
            raw,
            confidence=0.5,
            classes=None,
            class_names=_COCO_LIKE_NAMES,  # only covers 0..79
            img_w=640,
            img_h=640,
            input_shape=[1, 3, 640, 640],
        )

        assert len(result) == 1
        assert result[0].label == "999"


class TestPostprocessAnchorVsE2EDiscrimination:
    """Regression: small-N 2-class anchor outputs must still go through
    the anchor path even though they share ``feat_dim == 6`` with the
    YOLO26 e2e layout.  The synthetic outputs in
    :class:`TestOnnxRuntimePredict` rely on this — break the heuristic
    and they all flip to e2e parsing (cx/cy/w/h misread as x1/y1/x2/y2,
    column 4 probability read as confidence, column 5 probability
    silently treated as class id).
    """

    def test_two_class_synthetic_uses_anchor_path(self):
        # Same shape as ``test_predict_returns_prediction_result`` after
        # transpose: 3 detections, feat_dim=6, 2 classes.  The anchor
        # parser handles per-class argmax; the e2e parser would emit
        # nonsense.  ``len(result) == 3`` with labels in {cat, dog}
        # is only achievable through the anchor branch.
        raw = np.array(
            [
                [
                    [320, 320, 320],
                    [320, 320, 320],
                    [100, 50, 200],
                    [100, 50, 200],
                    [0.9, 0.3, 0.8],
                    [0.1, 0.7, 0.2],
                ]
            ],
            dtype=np.float32,
        )

        result = _postprocess(
            raw,
            confidence=0.2,  # keep all 3 anchors
            classes=None,
            class_names={0: "cat", 1: "dog"},
            img_w=640,
            img_h=640,
            input_shape=[1, 3, 640, 640],
            iou=1.0,  # disable NMS so the assertion is about routing
        )

        labels = {d.label for d in result}
        assert labels == {"cat", "dog"}
        assert all(0.0 <= d.confidence <= 1.0 for d in result)


@pytest.mark.parametrize("size", [224, 384])
def test_siglip2_uses_rgb_pixels_and_normalizes_the_pooled_vector(size):
    from PIL import Image

    from cyberwave.models.types import EmbeddingResult

    runtime = OnnxRuntime()
    ort = MagicMock()
    path = "/models/vision_model.onnx"
    session = ort.InferenceSession.return_value
    session.get_inputs.return_value = [
        SimpleNamespace(
            name="pixel_values", shape=["batch", "channels", "height", "width"]
        ),
    ]
    session.get_outputs.return_value = [
        SimpleNamespace(name="pooler_output", shape=[1, 768]),
        SimpleNamespace(name="last_hidden_state", shape=[1, (size // 16) ** 2, 768]),
    ]
    with patch.dict("sys.modules", {"onnxruntime": ort}):
        handle = runtime.load(path, device="cpu")

    pooled = np.zeros((1, 768), dtype=np.float32)
    pooled[0, :2] = [3, 4]
    session.run.return_value = [pooled]
    bgr = np.full((18, 30, 3), [0, 127, 255], dtype=np.uint8)
    for frame in (bgr, Image.fromarray(bgr[:, :, ::-1])):
        result = runtime.predict(handle, frame)
        outputs, inputs = session.run.call_args.args
        assert outputs == ["pooler_output"]
        pixels = inputs["pixel_values"]
        assert pixels.shape == (1, 3, size, size)
        assert pixels.dtype == np.float32
        np.testing.assert_allclose(pixels[0, :, 5, 10], [1, -1 / 255, -1], atol=1e-7)
        assert isinstance(result, EmbeddingResult)
        assert result.dim == 768
        np.testing.assert_allclose(result.vector[:2], [0.6, 0.8])

    pooled.fill(0)
    with pytest.raises(ValueError, match="invalid embedding"):
        runtime.predict(handle, bgr)


def test_siglip2_reference_parity_when_checkpoints_are_available(tmp_path):
    """Set both paths to run the CYB-4647 cosine check without network access."""
    import os

    checkpoint = os.environ.get("SIGLIP2_ONNX_PATH")
    reference = os.environ.get("SIGLIP2_TRANSFORMERS_DIR")
    if not checkpoint or not reference:
        pytest.skip("requires the catalog ONNX file and the Google B/16 224 checkpoint")

    import torch
    from PIL import Image
    from transformers import AutoImageProcessor, SiglipVisionModel

    processor = AutoImageProcessor.from_pretrained(
        reference, use_fast=False, local_files_only=True
    )
    model = SiglipVisionModel.from_pretrained(reference, local_files_only=True).eval()
    runtime = OnnxRuntime()
    catalog_path = tmp_path / "siglip2-base-patch16-224.onnx"
    catalog_path.symlink_to(os.path.abspath(checkpoint))
    handle = runtime.load(str(catalog_path), device="cpu")
    rgb = np.random.default_rng(42).integers(0, 256, (317, 493, 3), dtype=np.uint8)
    image = Image.fromarray(rgb)
    with torch.inference_mode():
        expected = (
            model(**processor(images=image, return_tensors="pt"))
            .pooler_output[0]
            .numpy()
        )
    actual = runtime.predict(handle, image).vector
    assert np.dot(expected / np.linalg.norm(expected), actual) >= 0.99


def test_siglip2_caches_tensorrt_engines_for_cuda_workers(tmp_path):
    ort = MagicMock()
    ort.get_available_providers.return_value = [
        "TensorrtExecutionProvider",
        "CUDAExecutionProvider",
    ]
    session = ort.InferenceSession.return_value
    session.get_inputs.return_value = [
        SimpleNamespace(name="pixel_values", shape=[1, 3, 224, 224])
    ]
    session.get_outputs.return_value = [
        SimpleNamespace(name="pooler_output", shape=[1, 768])
    ]
    path = tmp_path / "vision_model.onnx"
    with patch.dict("sys.modules", {"onnxruntime": ort}):
        OnnxRuntime().load(str(path), device="cuda", model_kind="embedding")

    providers = ort.InferenceSession.call_args.kwargs["providers"]
    name, options = providers[0]
    assert name == "TensorrtExecutionProvider"
    assert options["trt_fp16_enable"]
    assert options["trt_engine_cache_enable"]
    assert options["trt_timing_cache_enable"]
    cache = tmp_path / ".trt-cache" / path.stem
    assert cache.is_dir()
    assert (
        options["trt_engine_cache_path"]
        == options["trt_timing_cache_path"]
        == str(cache)
    )
    assert providers[1:] == ["CUDAExecutionProvider", "CPUExecutionProvider"]
