"""Singleton YOLO11n CPU inference engine for OnionIQ with class-agnostic NMS and duplicate flagging."""

from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from .config import CPU_THREADS, DEFAULT_CONFIDENCE_THRESHOLD, INFERENCE_IMAGE_SIZE, MODEL_PATH

# Canonical class name normalization
CLASS_CANONICAL_MAP = {
    "healthy": "Healthy",
    "mold": "Mold",
    "mould": "Mold",
    "rotten": "Rotten",
    "rot": "Rotten",
    "sprouted": "Sprouted",
    "sprout": "Sprouted",
}

DEFAULT_NMS_IOU_THRESHOLD = 0.50
NESTED_DUPLICATE_IOMIN_THRESHOLD = 0.80
SUSPECTED_DUPLICATE_IOU_THRESHOLD = 0.30
SUSPECTED_DUPLICATE_IOMIN_THRESHOLD = 0.50
MODEL_VERSION_TAG = "YOLO11n-onioniq_v3"


class ModelLoadError(RuntimeError):
    """Raised when the YOLO11n model cannot be loaded."""


class InferenceError(RuntimeError):
    """Raised when YOLO inference fails."""


def _box_overlap_metrics(a: dict[str, Any], b: dict[str, Any]) -> tuple[float, float]:
    """Return (IoU, IoMin) between two detection bounding boxes."""
    x1 = max(float(a["bbox_x1"]), float(b["bbox_x1"]))
    y1 = max(float(a["bbox_y1"]), float(b["bbox_y1"]))
    x2 = min(float(a["bbox_x2"]), float(b["bbox_x2"]))
    y2 = min(float(a["bbox_y2"]), float(b["bbox_y2"]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0, 0.0
    area_a = max(0.0, float(a["bbox_x2"]) - float(a["bbox_x1"])) * max(0.0, float(a["bbox_y2"]) - float(a["bbox_y1"]))
    area_b = max(0.0, float(b["bbox_x2"]) - float(b["bbox_x1"])) * max(0.0, float(b["bbox_y2"]) - float(b["bbox_y1"]))
    union = area_a + area_b - inter
    min_area = min(area_a, area_b)
    iou = inter / union if union > 0.0 else 0.0
    io_min = inter / min_area if min_area > 0.0 else 0.0
    return iou, io_min


def postprocess_detections(raw_detections: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Suppress nested duplicate boxes on the same bulb and flag moderate overlaps for review.

    Preserves genuinely adjacent/overlapping onions while preventing double-counting when a
    lower-confidence box sits almost entirely inside a higher-confidence detection.
    """
    if len(raw_detections) <= 1:
        for d in raw_detections:
            d["is_suspected_duplicate"] = False
        return raw_detections, 0

    # Sort descending by confidence so the highest-confidence box wins nested collisions
    ranked = sorted(raw_detections, key=lambda d: float(d["confidence"]), reverse=True)
    kept: list[dict[str, Any]] = []
    suppressed_count = 0

    for cand in ranked:
        is_nested_dup = False
        for existing in kept:
            iou, io_min = _box_overlap_metrics(existing, cand)
            if iou >= DEFAULT_NMS_IOU_THRESHOLD or io_min >= NESTED_DUPLICATE_IOMIN_THRESHOLD:
                is_nested_dup = True
                break
        if is_nested_dup:
            suppressed_count += 1
        else:
            cand["is_suspected_duplicate"] = False
            kept.append(cand)

    # Flag remaining moderate overlaps for inspector review rather than silently deleting valid nearby bulbs
    for i in range(len(kept)):
        for j in range(i + 1, len(kept)):
            iou, io_min = _box_overlap_metrics(kept[i], kept[j])
            if iou >= SUSPECTED_DUPLICATE_IOU_THRESHOLD or io_min >= SUSPECTED_DUPLICATE_IOMIN_THRESHOLD:
                # Flag the lower-confidence box in the pair
                lower = kept[j] if float(kept[i]["confidence"]) >= float(kept[j]["confidence"]) else kept[i]
                lower["is_suspected_duplicate"] = True

    return kept, suppressed_count


class OnionYOLOService:
    """Thread-safe singleton wrapper around the trained YOLO11n checkpoint."""

    def __init__(self, model_path: Path | None = None) -> None:
        self._model_path = model_path or MODEL_PATH
        self._model: Any = None
        self._class_names: dict[int, str] = {}
        self._lock = threading.Lock()
        self._load_error: str | None = None
        self._last_inference_ok: bool | None = None
        self._last_inference_ms: float | None = None
        self._last_inference_error: str | None = None

    def load(self) -> None:
        """Load the trained YOLO11n model once on CPU."""
        with self._lock:
            if self._model is not None:
                return
            if not self._model_path.exists():
                self._load_error = f"Model file not found at {self._model_path}"
                raise ModelLoadError(self._load_error)

            try:
                if hasattr(os, "add_dll_directory"):
                    venv_scripts_dir = Path(sys.executable).resolve().parent
                    if venv_scripts_dir.exists():
                        os.add_dll_directory(str(venv_scripts_dir))
                import torch
                from ultralytics import YOLO

                torch.set_num_threads(max(1, CPU_THREADS))
                model = YOLO(str(self._model_path))

                # Read actual class mapping directly from model.names
                raw_names = getattr(model, "names", None)
                if not raw_names:
                    raise ModelLoadError("Loaded YOLO model has no class names mapping.")

                if isinstance(raw_names, list):
                    raw_names = {idx: name for idx, name in enumerate(raw_names)}

                normalized_map: dict[int, str] = {}
                for cls_id, cls_label in raw_names.items():
                    key = str(cls_label).strip().lower()
                    normalized_map[int(cls_id)] = CLASS_CANONICAL_MAP.get(key, str(cls_label).strip())

                self._model = model
                self._class_names = normalized_map
                self._load_error = None
            except ModelLoadError:
                raise
            except Exception as exc:
                self._load_error = f"Failed to load YOLO model: {exc}"
                raise ModelLoadError(self._load_error) from exc

    def get_model_info(self) -> dict[str, Any]:
        """Return model metadata, actual loaded class mapping, and live inference telemetry."""
        loaded = self._model is not None
        size_mb = round(self._model_path.stat().st_size / (1024 * 1024), 2) if self._model_path.exists() else None
        return {
            "loaded": loaded,
            "model_filename": self._model_path.name,
            "model_version": MODEL_VERSION_TAG,
            "model_size_mb": size_mb,
            "architecture": "YOLO11n",
            "device": "cpu",
            "input_size": INFERENCE_IMAGE_SIZE,
            "nms_iou_threshold": DEFAULT_NMS_IOU_THRESHOLD,
            "agnostic_nms": True,
            "classes": self._class_names if loaded else {},
            "default_confidence_threshold": DEFAULT_CONFIDENCE_THRESHOLD,
            "last_inference_ok": self._last_inference_ok,
            "last_inference_ms": self._last_inference_ms,
            "last_inference_error": self._last_inference_error,
            "error": self._load_error,
        }

    def predict(
        self,
        bgr_image: np.ndarray,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    ) -> list[dict[str, Any]]:
        """Run CPU YOLO11n detection on a BGR image with class-agnostic NMS and duplicate flagging."""
        if self._model is None:
            self.load()

        conf = max(0.05, min(0.95, float(confidence_threshold)))
        t0 = time.perf_counter()

        try:
            with self._lock:
                results = self._model.predict(
                    source=bgr_image,
                    conf=conf,
                    iou=DEFAULT_NMS_IOU_THRESHOLD,
                    agnostic_nms=True,
                    imgsz=INFERENCE_IMAGE_SIZE,
                    device="cpu",
                    verbose=False,
                )
            self._last_inference_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            self._last_inference_ok = True
            self._last_inference_error = None
        except Exception as exc:
            self._last_inference_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            self._last_inference_ok = False
            self._last_inference_error = str(exc)
            raise InferenceError(f"YOLO inference failed: {exc}") from exc

        if not results:
            return []

        result = results[0]
        boxes = getattr(result, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return []

        xyxy_list = boxes.xyxy.cpu().tolist()
        conf_list = boxes.conf.cpu().tolist()
        cls_list = boxes.cls.cpu().tolist()

        detections: list[dict[str, Any]] = []
        for idx, (coords, score, cls_id_raw) in enumerate(zip(xyxy_list, conf_list, cls_list)):
            x1, y1, x2, y2 = [float(v) for v in coords]
            cls_id = int(cls_id_raw)
            cls_name = self._class_names.get(cls_id, "Unknown")
            detections.append(
                {
                    "onion_index": idx + 1,
                    "class_id": cls_id,
                    "ai_class": cls_name,
                    "final_class": cls_name,
                    "confidence": round(float(score), 4),
                    "bbox_x1": round(x1, 2),
                    "bbox_y1": round(y1, 2),
                    "bbox_x2": round(x2, 2),
                    "bbox_y2": round(y2, 2),
                    "bbox_width_px": round(max(0.0, x2 - x1), 2),
                    "bbox_height_px": round(max(0.0, y2 - y1), 2),
                    "estimated_diameter_mm": None,
                    "is_undersized": None,
                    "inspector_corrected": False,
                    "is_excluded": False,
                    "exclusion_reason": None,
                    "correction_reason": None,
                    "is_suspected_duplicate": False,
                    "individual_grade": None,
                }
            )

        detections, _suppressed = postprocess_detections(detections)

        # Sort left-to-right, top-to-bottom for consistent numbering
        detections.sort(key=lambda d: (round(d["bbox_y1"] / 40.0), d["bbox_x1"]))
        for idx, det in enumerate(detections):
            det["onion_index"] = idx + 1

        return detections


_service_instance: OnionYOLOService | None = None
_service_lock = threading.Lock()


def get_yolo_service() -> OnionYOLOService:
    """Return the singleton OnionYOLOService instance."""
    global _service_instance
    with _service_lock:
        if _service_instance is None:
            _service_instance = OnionYOLOService()
        return _service_instance
