"""Image validation, quality checks, annotation, and cropping utilities."""

from __future__ import annotations

import io
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from .config import (
    ALLOWED_IMAGE_FORMATS,
    BLUR_LAPLACIAN_THRESHOLD,
    LOW_LIGHT_MEAN_LUMA,
    MAX_IMAGE_BYTES,
    MAX_IMAGE_DIMENSION,
    MIN_IMAGE_DIMENSION,
    OVEREXPOSED_MEAN_LUMA,
    UPLOADS_DIR,
)

# BGR colors for OpenCV drawing matching OnionIQ UI condition palette
CONDITION_BGR_COLORS: dict[str, tuple[int, int, int]] = {
    "Healthy": (74, 163, 22),     # #16A34A Green
    "Mold": (12, 88, 234),        # #EA580C Orange
    "Rotten": (38, 38, 220),      # #DC2626 Red
    "Sprouted": (6, 158, 234),    # #EA9E06 Amber/Yellow
    "Unknown": (139, 116, 100),   # #64748B Grey
}


class ImageValidationError(ValueError):
    """Raised when an uploaded image fails validation or decoding."""


@dataclass
class ValidatedImage:
    """Validated RGB image metadata and BGR OpenCV array."""

    original_filename: str
    stored_filename: str
    stored_path: Path
    width: int
    height: int
    bgr_image: np.ndarray
    brightness_score: float
    blur_score: float
    quality_warnings: list[str]


def validate_and_save_image(file_bytes: bytes, original_filename: str) -> ValidatedImage:
    """Validate raw image bytes, compute lighting/blur checks, and save safely."""
    if not file_bytes:
        raise ImageValidationError("Uploaded image file is empty.")
    if len(file_bytes) > MAX_IMAGE_BYTES:
        raise ImageValidationError(
            f"Image exceeds maximum allowed size of {MAX_IMAGE_BYTES // (1024 * 1024)} MB."
        )

    try:
        with Image.open(io.BytesIO(file_bytes)) as probe:
            fmt = (probe.format or "").upper()
            if fmt not in ALLOWED_IMAGE_FORMATS:
                raise ImageValidationError(
                    f"Unsupported image format '{fmt or 'unknown'}'. Allowed: JPEG, PNG, WEBP, BMP."
                )
            probe.verify()

        with Image.open(io.BytesIO(file_bytes)) as img:
            img = ImageOps.exif_transpose(img)
            if img.mode != "RGB":
                img = img.convert("RGB")
            width, height = img.size

            if width < MIN_IMAGE_DIMENSION or height < MIN_IMAGE_DIMENSION:
                raise ImageValidationError(
                    f"Image dimensions ({width}x{height}) are too small. Minimum is {MIN_IMAGE_DIMENSION}x{MIN_IMAGE_DIMENSION}."
                )
            if width > MAX_IMAGE_DIMENSION or height > MAX_IMAGE_DIMENSION:
                # Downscale smoothly to cap RAM on 8 GB laptop while preserving aspect ratio
                img.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
                width, height = img.size

            rgb_array = np.array(img, dtype=np.uint8)
    except ImageValidationError:
        raise
    except (UnidentifiedImageError, OSError, ValueError, ImportError) as exc:
        raise ImageValidationError("Corrupted or unreadable image file.") from exc

    bgr_image = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2BGR)
    brightness_score, blur_score, quality_warnings = assess_image_quality(bgr_image)

    safe_stem = Path(original_filename or "upload").stem
    safe_stem = "".join(c for c in safe_stem if c.isalnum() or c in ("-", "_"))[:32] or "onion"
    stored_filename = f"{safe_stem}_{uuid.uuid4().hex[:12]}.jpg"
    originals_dir = UPLOADS_DIR / "originals"
    originals_dir.mkdir(parents=True, exist_ok=True)
    stored_path = originals_dir / stored_filename

    cv2.imwrite(str(stored_path), bgr_image, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

    return ValidatedImage(
        original_filename=Path(original_filename or "upload.jpg").name,
        stored_filename=stored_filename,
        stored_path=stored_path,
        width=width,
        height=height,
        bgr_image=bgr_image,
        brightness_score=brightness_score,
        blur_score=blur_score,
        quality_warnings=quality_warnings,
    )


def assess_image_quality(bgr_image: np.ndarray) -> tuple[float, float, list[str]]:
    """Compute actual brightness (luma) and blur (Laplacian variance) warnings."""
    gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)
    brightness_score = round(float(np.mean(gray)), 2)
    blur_score = round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 2)

    warnings: list[str] = []
    if brightness_score < LOW_LIGHT_MEAN_LUMA:
        warnings.append(
            f"Poor lighting detected (mean brightness {brightness_score:.1f}/255). Use brighter, even lighting."
        )
    elif brightness_score > OVEREXPOSED_MEAN_LUMA:
        warnings.append(
            f"Image appears overexposed (mean brightness {brightness_score:.1f}/255). Reduce glare."
        )

    if blur_score < BLUR_LAPLACIAN_THRESHOLD:
        warnings.append(
            f"Image may be blurred (sharpness score {blur_score:.1f}). Hold camera steady for clearer analysis."
        )

    return brightness_score, blur_score, warnings


def draw_annotations_and_crops(
    bgr_image: np.ndarray,
    detections: list[dict[str, Any]],
    image_stem: str,
    calibration_dict: dict[str, Any] | None = None,
) -> tuple[str, list[str | None]]:
    """Draw bounding boxes, labels, and optional calibration line, and save onion crops."""
    annotated = bgr_image.copy()
    h, w = annotated.shape[:2]
    thickness = max(2, int(round(min(h, w) / 280)))
    font_scale = max(0.5, min(1.0, min(h, w) / 720.0))

    # Draw calibration marker overlay if present
    if calibration_dict and calibration_dict.get("calibrated"):
        p1 = calibration_dict["p1"]
        p2 = calibration_dict["p2"]
        pt1 = (int(round(p1["x"])), int(round(p1["y"])))
        pt2 = (int(round(p2["x"])), int(round(p2["y"])))
        cv2.line(annotated, pt1, pt2, (255, 190, 50), thickness + 1)
        cv2.circle(annotated, pt1, thickness * 2 + 2, (255, 190, 50), -1)
        cv2.circle(annotated, pt2, thickness * 2 + 2, (255, 190, 50), -1)
        mid = ((pt1[0] + pt2[0]) // 2, max(20, (pt1[1] + pt2[1]) // 2 - 10))
        cv2.putText(
            annotated,
            f"Ref: {calibration_dict['marker_length_mm']} mm",
            mid,
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale * 0.85,
            (255, 220, 80),
            max(1, thickness - 1),
            cv2.LINE_AA,
        )

    crops_dir = UPLOADS_DIR / "crops"
    annotated_dir = UPLOADS_DIR / "annotated"
    crops_dir.mkdir(parents=True, exist_ok=True)
    annotated_dir.mkdir(parents=True, exist_ok=True)

    crop_filenames: list[str | None] = []

    for idx, det in enumerate(detections):
        x1 = max(0, int(round(det["bbox_x1"])))
        y1 = max(0, int(round(det["bbox_y1"])))
        x2 = min(w - 1, int(round(det["bbox_x2"])))
        y2 = min(h - 1, int(round(det["bbox_y2"])))

        cls_name = det.get("final_class") or det.get("ai_class", "Unknown")
        conf = float(det.get("confidence", 0.0))
        color = CONDITION_BGR_COLORS.get(cls_name, CONDITION_BGR_COLORS["Unknown"])

        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)

        label = f"#{idx + 1} {cls_name} {conf:.2f}"
        if det.get("estimated_diameter_mm") is not None:
            label += f" ({det['estimated_diameter_mm']:.1f}mm)"

        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, max(1, thickness - 1))
        label_y1 = max(0, y1 - th - baseline - 6)
        label_y2 = label_y1 + th + baseline + 6
        label_x2 = min(w - 1, x1 + tw + 10)
        cv2.rectangle(annotated, (x1, label_y1), (label_x2, label_y2), color, -1)
        cv2.putText(
            annotated,
            label,
            (x1 + 5, label_y2 - baseline - 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            max(1, thickness - 1),
            cv2.LINE_AA,
        )

        # Save lightweight crop thumbnail
        if x2 > x1 + 4 and y2 > y1 + 4:
            crop = bgr_image[y1:y2, x1:x2]
            crop_pil = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
            crop_pil.thumbnail((220, 220), Image.Resampling.LANCZOS)
            crop_name = f"{image_stem}_crop_{idx + 1}_{uuid.uuid4().hex[:6]}.jpg"
            crop_pil.save(crops_dir / crop_name, format="JPEG", quality=85)
            crop_filenames.append(crop_name)
        else:
            crop_filenames.append(None)

    annotated_name = f"{image_stem}_annotated_{uuid.uuid4().hex[:8]}.jpg"
    cv2.imwrite(str(annotated_dir / annotated_name), annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 90])

    return annotated_name, crop_filenames
