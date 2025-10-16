from typing import List, Dict, Any, Optional
import os
import logging
from PIL import Image
import numpy as np

try:
    # ultralytics >=8.2.x provides YOLO class
    from ultralytics import YOLO
except Exception as e:
    YOLO = None  # Will raise informative error upon use


class YoloDetector:
    """
    Thin wrapper around Ultralytics YOLO to run inference and return
    normalized and pixel coordinates along with class names and confidences.
    """

    def __init__(self, weights_path: str, class_names_path: Optional[str] = None, device: Optional[str] = None):
        # Logger (debugging)
        self.logger = logging.getLogger(__name__)
        if not self.logger.handlers:
            logging.basicConfig(level=os.environ.get(
                "YOLO_API_LOGLEVEL", "INFO"))
            # Logger (debugging) end
        if YOLO is None:
            raise RuntimeError(
                "ultralytics package not installed. Install with: pip install ultralytics")

        if not os.path.exists(weights_path):
            raise FileNotFoundError(f"Weights not found at: {weights_path}")
        # Logger (debugging)
        self.logger.info(f"Loading YOLO weights from: {weights_path}")
        # Logger (debugging) end
        self.model = YOLO(weights_path)
        # Prefer names from model if available; fallback to obj.names file
        self.class_id_to_name = self._load_class_names(class_names_path)
        self.device = device  # let ultralytics auto-select if None
        # Logger (debugging)
        self.logger.info(
            f"Detector initialized. device={self.device or 'auto'}, classes={len(self.class_id_to_name) if self.class_id_to_name else 'unknown'}")
        # Logger (debugging) end

    def _load_class_names(self, class_names_path: Optional[str]) -> Dict[int, str]:
        # Try model-provided names first
        if hasattr(self.model, 'names') and isinstance(self.model.names, (list, dict)):
            if isinstance(self.model.names, dict):
                return {int(k): str(v) for k, v in self.model.names.items()}
            return {i: str(name) for i, name in enumerate(self.model.names)}

        # Fallback to obj.names file where each line is a class name
        if class_names_path and os.path.exists(class_names_path):
            with open(class_names_path, 'r', encoding='utf-8') as f:
                names = [line.strip() for line in f if line.strip()]
            return {i: name for i, name in enumerate(names)}

        # Final fallback
        return {}

    def _image_size(self, im: Image.Image) -> tuple[int, int]:
        return im.size  # (width, height)

    def _to_normalized(self, xyxy: np.ndarray, img_w: int, img_h: int) -> Dict[str, float]:
        x_min, y_min, x_max, y_max = xyxy.tolist()
        w = x_max - x_min
        h = y_max - y_min
        x_center = x_min + w / 2.0
        y_center = y_min + h / 2.0
        return {
            "x_center": x_center / img_w,
            "y_center": y_center / img_h,
            "width": w / img_w,
            "height": h / img_h,
        }

    # Debugging (iou, imgsz)
    def detect_on_image(self, image_path: str, conf: float = 0.25, iou: float = 0.45, imgsz: Optional[int] = None, return_raw: bool = False) -> Dict[str, Any]:
        # Debugging (iou, imgsz)
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")

        # debugging
        self.logger.info(
            f"Detect image_path={image_path}, conf={conf}, device={self.device or 'auto'}")
        # debugging end
        image = Image.open(image_path).convert('RGB')
        img_w, img_h = self._image_size(image)

        # debugging
        predict_kwargs = {"conf": conf,
                          "device": self.device, "verbose": False, "iou": iou}
        if imgsz is not None:
            predict_kwargs["imgsz"] = imgsz
        results = self.model.predict(source=np.array(image), **predict_kwargs)
        num_results = 0 if results is None else len(results)
        self.logger.debug(f"model.predict results={num_results}")
        # debugging end
        detections: List[Dict[str, Any]] = []

        if not results:
            # debugging
            self.logger.warning("No results returned by model.predict")
            debug_info = {
                "num_results": 0,
                "num_boxes": 0,
                "conf_threshold": conf,
                "device": self.device or "auto",
                "classes_loaded": list(self.class_id_to_name.values()) if self.class_id_to_name else None
            } if return_raw else None
            # debugging end
            return {"image_path": image_path,
                    "image_width": img_w,
                    "image_height": img_h,
                    "detections": detections,
                    # debugging
                    "raw": [] if return_raw else None,
                    "debug": debug_info}
            # debugging end

        result = results[0]
        boxes = result.boxes  # ultralytics Boxes object
        # debugging
        try:
            num_boxes = 0 if boxes is None else int(
                getattr(boxes.xyxy, 'shape', [0])[0])
        except Exception:
            try:
                num_boxes = len(boxes)
            except Exception:
                num_boxes = 0
        self.logger.info(f"Boxes found={num_boxes}")
        # debugging end

        for i in range(len(boxes)):
            xyxy = boxes.xyxy[i].cpu().numpy()  # [x1, y1, x2, y2]
            conf_score = float(boxes.conf[i].cpu().numpy())
            cls_id = int(boxes.cls[i].cpu().numpy())
            cls_name = self.class_id_to_name.get(cls_id, str(cls_id))

            x_min, y_min, x_max, y_max = [int(v) for v in xyxy.tolist()]
            norm = self._to_normalized(xyxy, img_w, img_h)

            detections.append({
                "class_id": cls_id,
                "class_name": cls_name,
                "confidence": conf_score,
                "bbox_pixel": {
                    "x_min": x_min, "y_min": y_min, "x_max": x_max, "y_max": y_max,
                    "width": x_max - x_min, "height": y_max - y_min,
                    "x_center": int((x_min + x_max) / 2), "y_center": int((y_min + y_max) / 2)
                },
                "bbox_normalized": {
                    "x_center": round(norm["x_center"], 6),
                    "y_center": round(norm["y_center"], 6),
                    "width": round(norm["width"], 6),
                    "height": round(norm["height"], 6)
                },
            })

        # debugging
        debug_info = None
        if return_raw:
            # Gather small samples of raw tensors for inspection
            try:
                xyxy_sample = boxes.xyxy[:5].cpu().numpy(
                ).tolist() if hasattr(boxes, 'xyxy') else []
            except Exception:
                xyxy_sample = []
            try:
                conf_sample = boxes.conf[:5].cpu().numpy(
                ).tolist() if hasattr(boxes, 'conf') else []
            except Exception:
                conf_sample = []
            try:
                cls_sample = boxes.cls[:5].cpu().numpy(
                ).tolist() if hasattr(boxes, 'cls') else []
            except Exception:
                cls_sample = []

            model_names = None
            try:
                model_names = self.model.names if hasattr(
                    self.model, 'names') else None
            except Exception:
                model_names = None

            model_nc = None
            try:
                model_nc = self.model.nc if hasattr(self.model, 'nc') else None
            except Exception:
                model_nc = None

            debug_info = {
                "num_results": num_results,
                "num_boxes": len(detections),
                "conf_threshold": conf,
                "iou_threshold": iou,
                "imgsz": imgsz,
                "device": self.device or "auto",
                "classes_loaded": list(self.class_id_to_name.values()) if self.class_id_to_name else None,
                "orig_shape": getattr(result, 'orig_shape', None),
                "model_names": model_names,
                "model_nc": model_nc,
                "raw_boxes_xyxy_sample": xyxy_sample,
                "raw_boxes_conf_sample": conf_sample,
                "raw_boxes_cls_sample": cls_sample
            }
            # debugging end

        return {
            "image_path": image_path,
            "image_width": img_w,
            "image_height": img_h,
            "detections": detections,
            "debug": debug_info
        }
