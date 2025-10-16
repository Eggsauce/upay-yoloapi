from typing import List, Optional
from pydantic import BaseModel, Field, validator
import os
import json


class BoundingBox(BaseModel):
    class_id: int = Field(..., ge=0,
                          description="Class ID of the detected object")
    x_center: float = Field(..., ge=0.0, le=1.0,
                            description="Normalized x-center coordinate (0-1)")
    y_center: float = Field(..., ge=0.0, le=1.0,
                            description="Normalized y-center coordinate (0-1)")
    width: float = Field(..., ge=0.0, le=1.0,
                         description="Normalized width (0-1)")
    height: float = Field(..., ge=0.0, le=1.0,
                          description="Normalized height (0-1)")

    @validator('x_center', 'y_center', 'width', 'height')
    def validate_normalized_coordinates(cls, v):
        if not 0 <= v <= 1:
            raise ValueError(
                'All coordinates must be normalized between 0 and 1')
        return v

    def to_yolo_format(self) -> str:
        """Convert to YOLO format string"""
        return f"{self.class_id} {self.x_center:.6f} {self.y_center:.6f} {self.width:.6f} {self.height:.6f}"

    def to_pixel_coordinates(self, image_width: int, image_height: int) -> dict:
        """Convert normalized coordinates to pixel coordinates"""
        return {
            "class_id": self.class_id,
            "x_center": int(self.x_center * image_width),
            "y_center": int(self.y_center * image_height),
            "width": int(self.width * image_width),
            "height": int(self.height * image_height),
            "x_min": int((self.x_center - self.width / 2) * image_width),
            "y_min": int((self.y_center - self.height / 2) * image_height),
            "x_max": int((self.x_center + self.width / 2) * image_width),
            "y_max": int((self.y_center + self.height / 2) * image_height)
        }

    @classmethod
    def from_yolo_line(cls, line: str) -> 'BoundingBox':
        """Create BoundingBox from YOLO format line"""
        parts = line.strip().split()
        if len(parts) != 5:
            raise ValueError(
                f"Invalid YOLO format: expected 5 values, got {len(parts)}")

        return cls(
            class_id=int(parts[0]),
            x_center=float(parts[1]),
            y_center=float(parts[2]),
            width=float(parts[3]),
            height=float(parts[4])
        )


class YOLOAnnotation:
    def __init__(self, image_name: str, bounding_boxes: List[BoundingBox]):
        self.image_name = image_name
        self.bounding_boxes = bounding_boxes

    def to_dict(self) -> dict:
        return {
            "image_name": self.image_name,
            "bounding_boxes": [box.dict() for box in self.bounding_boxes]
        }

    @classmethod
    def from_txt_file(cls, file_path: str) -> 'YOLOAnnotation':
        """Load YOLO annotation from .txt file"""
        image_name = os.path.splitext(os.path.basename(file_path))[0]
        bounding_boxes = []

        with open(file_path, 'r') as f:
            for line in f:
                line = line.strip()
                if line:
                    bounding_boxes.append(BoundingBox.from_yolo_line(line))

        return cls(image_name, bounding_boxes)

    def save_to_txt(self, file_path: str):
        """Save annotation to YOLO format .txt file"""
        with open(file_path, 'w') as f:
            for box in self.bounding_boxes:
                f.write(box.to_yolo_format() + '\n')

    def save_to_json(self, file_path: str):
        """Save annotation to JSON format"""
        with open(file_path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)
