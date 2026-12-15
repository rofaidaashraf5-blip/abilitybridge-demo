"""COCO object detection with the YOLO11n weights.

Same detection and de-duplication logic as `app/services/vision_service.py`
in the AbilityBridge-AI project. The optional OWL-ViT open-vocabulary path is
removed: it needs a `transformers` install and a ~600 MB download, which does
not fit the Streamlit Community Cloud memory budget.
"""
from pathlib import Path

import cv2
import numpy as np


class VisionService:
    def __init__(self, weights_path="yolo11n.pt", confidence=0.30, image_size=640,
                 max_detections=100, iou=0.50):
        root = Path(__file__).resolve().parents[2]
        candidate = Path(weights_path)
        if not candidate.is_absolute():
            candidate = root / candidate
        self.weights_path = str(candidate)
        self.confidence = float(confidence)
        self.image_size = int(image_size)
        self.max_detections = int(max_detections)
        self.iou = float(iou)
        self.model = None
        self.error = None
        try:
            from ultralytics import YOLO
            if not candidate.is_file():
                raise FileNotFoundError(f"YOLO weights not found: {candidate}")
            self.model = YOLO(str(candidate))
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"

    @staticmethod
    def _read_frame(frame_or_image_path):
        if isinstance(frame_or_image_path, (str, Path)):
            frame = cv2.imread(str(frame_or_image_path))
            if frame is None:
                raise ValueError(f"Could not read image: {frame_or_image_path}")
        else:
            frame = frame_or_image_path
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            raise ValueError("No valid image/frame was provided.")
        return frame

    @staticmethod
    def _deduplicate(detections, threshold=0.78):
        detections.sort(key=lambda item: item["confidence"], reverse=True)
        kept = []
        for candidate in detections:
            ax1, ay1, ax2, ay2 = candidate["box"]
            area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
            duplicate = False
            for current in kept:
                if candidate["label"].casefold() != current["label"].casefold():
                    continue
                bx1, by1, bx2, by2 = current["box"]
                inter = max(0, min(ax2, bx2) - max(ax1, bx1)) * max(0, min(ay2, by2) - max(ay1, by1))
                area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
                union = area_a + area_b - inter
                if union and inter / union >= threshold:
                    duplicate = True
                    break
            if not duplicate:
                kept.append(candidate)
        return kept

    def detect(self, frame_or_image_path):
        if self.model is None:
            raise RuntimeError(f"YOLO is not ready. Details: {self.error}")
        frame = self._read_frame(frame_or_image_path)
        results = self.model.predict(
            source=frame, conf=self.confidence, iou=self.iou,
            imgsz=self.image_size, max_det=self.max_detections,
            agnostic_nms=False, verbose=False,
        )
        detections = []
        if results:
            result = results[0]
            names, boxes = result.names, result.boxes
            if boxes is not None:
                for box in boxes:
                    cls_id = int(box.cls.item())
                    conf = float(box.conf.item())
                    x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                    detections.append({
                        "label": str(names.get(cls_id, cls_id)),
                        "confidence": conf, "box": [x1, y1, x2, y2],
                        "source": "YOLO",
                    })
        return self._deduplicate(detections)
