"""SAM3 detection + Sam3TrackerVideo tracking pipeline.

SAM3 (ultralytics) -- text query based semantic detection (single image)
Sam3TrackerVideo (transformers) -- video object tracking with memory bank (streaming)
Both share the same Meta facebook/sam3 weights, different frameworks.

Usage:
    pipe = Sam3Pipeline()

    # Detection
    bbox = pipe.detect_best_bbox(rgb_image, queries=["a green cube"])

    # Multi-camera tracking (model 1개, session 카메라별)
    pipe.init_tracking("ec_sensor_1", frame_high, bbox_high)
    pipe.init_tracking("ec_sensor_2", frame_left, bbox_left)
    pipe.init_tracking("ec_sensor_3", frame_right, bbox_right)

    result = pipe.track_frame("ec_sensor_1", new_frame)
"""

import os
from dataclasses import dataclass, field

import cv2
import numpy as np
import torch
from PIL import Image as PILImage

# 같은 폴더의 .env 를 읽음 (모델 경로를 .env 에 적어둘 수 있게)
try:
    from dotenv import load_dotenv

    load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))
except ImportError:
    pass

# --- Defaults (경로는 .env 또는 환경변수로 지정) ---
# SAM3_MODEL_PATH     : ultralytics 용 sam3.pt 파일 경로 (HF facebook/sam3 에서 받음)
# SAM3_TRACKER_MODEL  : transformers 용 모델. HF id("facebook/sam3") 또는 받아둔 폴더 경로
# SAM3_TRACKER_CACHE  : (선택) HF 다운로드 캐시 폴더. 비우면 HF 기본 캐시 사용
MODELS_DIR = os.environ.get("VISION_MODELS_DIR", "")
SAM3_MODEL = os.environ.get("SAM3_MODEL_PATH", "sam3.pt")
SAM3_IMGSZ = 644
TRACKER_MODEL = os.environ.get("SAM3_TRACKER_MODEL", "facebook/sam3")
TRACKER_CACHE_DIR = os.environ.get("SAM3_TRACKER_CACHE") or None
TRACKER_KEEP_FRAMES = 8  # processed_frames max (num_maskmem=7 + 1)
TRACKER_LOST_THRESHOLD = 0.0  # object_score_logits threshold
TRACKER_LOST_REREGISTER = 5  # 연속 lost N프레임 이상이면 recovery 시작
TRACKER_GOOD_BUFFER_SIZE = 5  # 저장할 good frame 개수 (recovery 시 replay)

# Visualization (matches ros_bridge_node_piper_1_upgrade.py)
MASK_COLOR = (255, 0, 255)  # Neon magenta (RGB)
MASK_ALPHA = 0.75
BBOX_COLOR = (0, 255, 0)  # Green (RGB)


@dataclass
class _TrackerState:
    """카메라 1대의 tracking 상태."""

    session: object = None
    frame_idx: int = 0
    image_size: tuple = (0, 0)  # (H, W)
    last_bbox: tuple | None = None
    last_mask: np.ndarray | None = None
    consecutive_lost: int = 0
    good_buffer: list = field(default_factory=list)
    recovery_queue: list = field(default_factory=list)


class Sam3Pipeline:
    """SAM3 detection + Sam3TrackerVideo tracking pipeline.

    모델은 1개만 GPU에 로드하고, 카메라별 session을 따로 관리.
    """

    def __init__(
        self,
        models_dir: str = MODELS_DIR,
        sam3_model: str = SAM3_MODEL,
        sam3_imgsz: int = SAM3_IMGSZ,
        tracker_model: str = TRACKER_MODEL,
        tracker_cache_dir: str | None = None,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        lazy_tracker: bool = False,
    ):
        """lazy_tracker=True 면 tracker 는 첫 init_tracking() 때 로드 (이미지 1장만 쓸 때 메모리 절약)."""
        self._models_dir = models_dir
        self._sam3_model = sam3_model
        self._sam3_imgsz = sam3_imgsz
        self._tracker_model = tracker_model
        self._tracker_cache_dir = tracker_cache_dir or TRACKER_CACHE_DIR
        self._device = torch.device(device)
        self._dtype = dtype

        # Detector (ultralytics SAM3SemanticPredictor)
        self._predictor = None
        self.load_detector()

        # Tracker model (transformers, shared across all cameras)
        self._tracker = None
        self._processor = None
        if not lazy_tracker:
            self.load_tracker()

        # Per-camera tracking state
        self._states: dict[str, _TrackerState] = {}

    # ==========================================================
    # Detector (SAM3 — ultralytics)
    # ==========================================================

    def load_detector(self, conf: float = 0.5):
        """Load SAM3SemanticPredictor onto GPU."""
        from ultralytics.models.sam import SAM3SemanticPredictor

        model_path = os.path.join(self._models_dir, self._sam3_model)
        overrides = dict(
            conf=conf,
            task="segment",
            mode="predict",
            model=model_path,
            half=True,
            imgsz=self._sam3_imgsz,
            save=False,
            verbose=False,
        )
        self._predictor = SAM3SemanticPredictor(overrides=overrides)
        self._predictor.setup_model()

    def unload_detector(self):
        """Free detector GPU memory."""
        if self._predictor is not None:
            del self._predictor
            self._predictor = None
            torch.cuda.empty_cache()

    @property
    def detector_loaded(self) -> bool:
        return self._predictor is not None

    def detect(
        self,
        rgb_image: np.ndarray,
        queries: list[str],
        conf: float | None = None,
    ) -> list[dict]:
        """Run SAM3 detection on a single RGB image.

        conf: 이 값 미만 결과는 버림. 모델 자체 문턱은 load_detector(conf=0.5) 라서
              0.5 보다 낮추려면 load_detector(conf=...) 로 다시 로드해야 함.

        Returns:
            List of dicts sorted by confidence descending:
            [{"bbox": (x1,y1,x2,y2), "conf": float, "mask": np.ndarray|None}, ...]
        """
        if self._predictor is None:
            self.load_detector(conf or 0.5)

        bgr = rgb_image[..., ::-1].copy()
        src_shape = bgr.shape[:2]
        self._predictor.set_image(bgr)
        features = self._predictor.features

        results = []
        for query in queries:
            try:
                masks, boxes = self._predictor.inference_features(
                    features, src_shape=src_shape, text=[query]
                )
                if boxes is not None and len(boxes) > 0:
                    boxes_np = boxes.cpu().numpy()
                    masks_np = masks.cpu().numpy() if masks is not None else None
                    for i, box in enumerate(boxes_np):
                        results.append(
                            {
                                "bbox": tuple(int(v) for v in box[:4]),
                                "conf": float(box[4]) if len(box) > 4 else 0.0,
                                "mask": masks_np[i] if masks_np is not None else None,
                                "query": query,
                            }
                        )
            except Exception:
                continue

        if conf is not None:
            results = [r for r in results if r["conf"] >= conf]
        results.sort(key=lambda d: d["conf"], reverse=True)
        return results

    def detect_best(
        self,
        rgb_image: np.ndarray,
        queries: list[str],
        conf: float | None = None,
    ) -> dict | None:
        """Detect and return highest confidence result.

        Returns:
            {"bbox", "conf", "mask", "query"} or None
        """
        results = self.detect(rgb_image, queries, conf)
        return results[0] if results else None

    def detect_best_bbox(
        self,
        rgb_image: np.ndarray,
        queries: list[str],
        conf: float | None = None,
    ) -> tuple[int, int, int, int] | None:
        """Detect and return highest confidence bbox."""
        result = self.detect_best(rgb_image, queries, conf)
        return result["bbox"] if result else None

    # ==========================================================
    # Tracker (Sam3TrackerVideo — transformers)
    # ==========================================================

    def load_tracker(self):
        """Load Sam3TrackerVideoModel + processor onto GPU (shared)."""
        from transformers import Sam3TrackerVideoModel, Sam3TrackerVideoProcessor

        self._tracker = Sam3TrackerVideoModel.from_pretrained(
            self._tracker_model, cache_dir=self._tracker_cache_dir
        ).to(self._device, dtype=self._dtype)
        self._processor = Sam3TrackerVideoProcessor.from_pretrained(
            self._tracker_model, cache_dir=self._tracker_cache_dir
        )

    @property
    def tracker_loaded(self) -> bool:
        return self._tracker is not None

    def tracking_active(self, cam_id: str) -> bool:
        """Check if tracking is active for a camera."""
        return cam_id in self._states and self._states[cam_id].session is not None

    def stop_tracking(self, cam_id: str) -> None:
        """Stop and remove a tracker session."""
        if cam_id in self._states:
            del self._states[cam_id]

    def active_tracker_keys(self) -> set[str]:
        """현재 active한 모든 tracker key 반환."""
        return {k for k, v in self._states.items() if v.session is not None}

    def init_tracking(
        self,
        cam_id: str,
        rgb_image: np.ndarray,
        bbox: tuple[int, int, int, int],
    ):
        """Initialize tracking session for a camera.

        Args:
            cam_id: Camera identifier (e.g. "ec_sensor_1")
            rgb_image: First frame RGB (H, W, 3)
            bbox: (x1, y1, x2, y2) initial bounding box
        """
        if self._tracker is None:
            self.load_tracker()

        h, w = rgb_image.shape[:2]
        state = _TrackerState()
        state.image_size = (h, w)
        state.frame_idx = 0

        state.session = self._processor.init_video_session(
            inference_device=self._device,
            dtype=self._dtype,
        )

        x1, y1, x2, y2 = bbox
        self._processor.add_inputs_to_inference_session(
            inference_session=state.session,
            frame_idx=0,
            obj_ids=1,
            input_boxes=[[[x1, y1, x2, y2]]],
            original_size=(h, w),
        )

        pil = PILImage.fromarray(rgb_image)
        inputs = self._processor(images=pil, device=self._device, return_tensors="pt")
        with torch.inference_mode():
            self._tracker(inference_session=state.session, frame=inputs.pixel_values[0])

        state.last_bbox = bbox
        state.good_buffer = [(rgb_image.copy(), bbox)]
        state.frame_idx = 1

        self._states[cam_id] = state

    def track_frame(self, cam_id: str, rgb_image: np.ndarray) -> dict:
        """Track object in a new frame for the given camera.

        Returns:
            {
                "bbox": (x1,y1,x2,y2) | None,
                "mask": np.ndarray (bool H,W) | None,
                "score": float,
                "lost": bool,
                "recovering": bool,
                "frame_idx": int,
            }
        """
        state = self._states[cam_id]

        # Recovery 중: good frame을 모델에 replay
        if state.recovery_queue:
            good_rgb, good_bbox = state.recovery_queue.pop(0)
            self._forward_with_hint(state, good_rgb, good_bbox)
            state.frame_idx += 1
            _trim_session_data(state.session, TRACKER_KEEP_FRAMES)
            return {
                "bbox": None,
                "mask": None,
                "score": float("nan"),
                "lost": True,
                "recovering": True,
                "frame_idx": state.frame_idx - 1,
            }

        # 정상 추적
        pil = PILImage.fromarray(rgb_image)
        inputs = self._processor(images=pil, device=self._device, return_tensors="pt")

        with torch.inference_mode():
            output = self._tracker(
                inference_session=state.session,
                frame=inputs.pixel_values[0],
                frame_idx=state.frame_idx,
            )

        masks = self._processor.post_process_masks(
            [output.pred_masks],
            original_sizes=inputs.original_sizes,
            binarize=True,
        )[0]

        mask_squeezed = masks.squeeze()
        mask_bool = (
            mask_squeezed.cpu().numpy().astype(bool)
            if mask_squeezed.ndim == 2
            else None
        )
        bbox = mask_to_bbox(masks)

        score = output.object_score_logits
        score_val = float(score.squeeze()) if score is not None else float("nan")
        lost = score_val < TRACKER_LOST_THRESHOLD

        if bbox is not None and not lost:
            state.last_bbox = bbox
            state.last_mask = mask_bool
            state.consecutive_lost = 0
            state.good_buffer.append((rgb_image.copy(), bbox))
            if len(state.good_buffer) > TRACKER_GOOD_BUFFER_SIZE:
                state.good_buffer.pop(0)
        else:
            state.consecutive_lost += 1
            if state.consecutive_lost >= TRACKER_LOST_REREGISTER and state.good_buffer:
                state.recovery_queue = list(state.good_buffer)
                state.consecutive_lost = 0

        _trim_session_data(state.session, TRACKER_KEEP_FRAMES)

        frame_idx = state.frame_idx
        state.frame_idx += 1

        return {
            "bbox": bbox,
            "mask": mask_bool,
            "score": score_val,
            "lost": lost,
            "recovering": False,
            "frame_idx": frame_idx,
        }

    def get_state(self, cam_id: str) -> _TrackerState | None:
        """카메라의 현재 tracking state 반환."""
        return self._states.get(cam_id)

    def _forward_with_hint(
        self, state: _TrackerState, rgb_image: np.ndarray, bbox: tuple
    ):
        """good frame + bbox 힌트로 forward → memory bank에 좋은 기억 추가."""
        x1, y1, x2, y2 = bbox
        h, w = state.image_size
        self._processor.add_inputs_to_inference_session(
            inference_session=state.session,
            frame_idx=state.frame_idx,
            obj_ids=1,
            input_boxes=[[[x1, y1, x2, y2]]],
            original_size=(h, w),
        )
        pil = PILImage.fromarray(rgb_image)
        inputs = self._processor(images=pil, device=self._device, return_tensors="pt")
        with torch.inference_mode():
            self._tracker(
                inference_session=state.session,
                frame=inputs.pixel_values[0],
                frame_idx=state.frame_idx,
            )


# ==============================================================
# Utility functions
# ==============================================================


def _bbox_iou(a: tuple, b: tuple) -> float:
    """두 bbox (x1,y1,x2,y2)의 IoU 계산."""
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def mask_to_bbox(mask_tensor) -> tuple[int, int, int, int] | None:
    """Binary mask tensor → (x1, y1, x2, y2) bounding box."""
    if mask_tensor.ndim > 2:
        mask_tensor = mask_tensor.squeeze()
    if mask_tensor.dtype != torch.bool:
        mask_tensor = mask_tensor.bool()

    ys, xs = torch.where(mask_tensor)
    if len(ys) == 0:
        return None

    return (
        int(xs.min().item()),
        int(ys.min().item()),
        int(xs.max().item()),
        int(ys.max().item()),
    )


def draw_overlay(
    rgb: np.ndarray,
    mask_bool: np.ndarray | None = None,
    bbox: tuple[int, int, int, int] | None = None,
    mask_color: tuple[int, int, int] = MASK_COLOR,
    mask_alpha: float = MASK_ALPHA,
    bbox_color: tuple[int, int, int] = BBOX_COLOR,
) -> np.ndarray:
    """Draw mask overlay + bbox on RGB image. Returns RGB."""
    annotated = rgb.copy()

    if mask_bool is not None and mask_bool.any():
        overlay = annotated.copy()
        overlay[mask_bool] = mask_color
        annotated = cv2.addWeighted(overlay, mask_alpha, annotated, 1 - mask_alpha, 0)

    if bbox is not None:
        x1, y1, x2, y2 = bbox
        cv2.rectangle(annotated, (x1, y1), (x2, y2), bbox_color, 2)

    return annotated


def _trim_session_data(session, keep: int):
    """Delete old processed_frames + frame_outputs, keep latest ``keep`` entries.

    Safe because frame_idx is passed explicitly to model(),
    so it doesn't depend on len(processed_frames).
    """
    if session is None:
        return

    # 1) processed_frames (vision feature cache)
    if session.processed_frames is not None:
        keys = sorted(session.processed_frames.keys())
        if len(keys) > keep:
            for k in keys[:-keep]:
                del session.processed_frames[k]

    # 2) non_cond_frame_outputs + cond_frame_outputs
    for obj_dict in session.output_dict_per_obj.values():
        for storage_key in ("non_cond_frame_outputs", "cond_frame_outputs"):
            store = obj_dict.get(storage_key)
            if store is None:
                continue
            keys = sorted(store.keys())
            if len(keys) > keep:
                for k in keys[:-keep]:
                    del store[k]
