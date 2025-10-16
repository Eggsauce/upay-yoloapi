from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.responses import JSONResponse
from typing import List, Optional, Dict, Any
import os
import glob
from coordinate import BoundingBox, YOLOAnnotation
from detector import YoloDetector

app = FastAPI(
    title="YOLO Coordinate API",
    description="API for handling YOLO v11 coordinates and annotations",
    version="1.0.0"
)

# Global storage for loaded annotations
annotations_cache: Dict[str, YOLOAnnotation] = {}


@app.get("/")
def root():
    return {
        "message": "YOLO Coordinate API",
        "version": "1.0.0",
        "endpoints": {
            "load_annotations": "/load-annotations",
            "get_coordinates": "/coordinates/{image_name}",
            "get_all_coordinates": "/coordinates",
            "convert_to_pixels": "/convert-pixels/{image_name}",
            "upload_annotation": "/upload-annotation",
            "detect_from_path": "/detect/path",
            "detect_upload": "/detect/upload"
        }
    }


"""
Detection from image path using trained weights.
"""


@app.post("/detect/path")
def detect_from_path(
    image_path: str,
    weights_path: str = "runs/detect/train4/weights/best.pt",
    class_names_path: Optional[str] = "cvat/obj.names",
    conf: float = 0.05,
    # Debugging
    iou: float = 0.45,
    imgsz: Optional[int] = None,
    device: Optional[str] = None,
    debug: bool = False,
    target_class_name: Optional[str] = None,
    min_score: Optional[float] = None,
    return_top: bool = False
    # Debugging end
):
    """
    Run detection on an image file path using trained weights.
    Returns detections with pixel and normalized coordinates.
    """
    if not os.path.exists(image_path):
        raise HTTPException(
            status_code=404, detail=f"Image not found: {image_path}")

    try:
        detector = YoloDetector(weights_path=weights_path,
                                class_names_path=class_names_path, device=device)
        # Debugging
        result = detector.detect_on_image(
            image_path=image_path, conf=conf, iou=iou, imgsz=imgsz, return_raw=debug)

        detections = result.get("detections", [])
        # Apply optional filters
        if target_class_name is not None:
            detections = [d for d in detections if d.get(
                "class_name") == target_class_name]
        if min_score is not None:
            detections = [d for d in detections if d.get(
                "confidence", 0.0) >= float(min_score)]
        if return_top and detections:
            detections = [
                max(detections, key=lambda d: d.get("confidence", 0.0))]

        result["detections"] = detections
        # Debugging end
        return result
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except RuntimeError as e:
        # Likely ultralytics missing
        raise HTTPException(status_code=500, detail=str(e))
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Detection error: {str(e)}")


@app.post("/detect/upload")
async def detect_upload(
    file: UploadFile = File(...),
    weights_path: str = "runs/detect/train4/weights/best.pt",
    class_names_path: Optional[str] = "cvat/obj.names",
    conf: float = 0.05,
    # Debugging
    iou: float = 0.45,
    imgsz: Optional[int] = None,
    device: Optional[str] = None,
    debug: bool = False,
    target_class_name: Optional[str] = None,
    min_score: Optional[float] = None,
    return_top: bool = False
    # Debugging end
):
    """
    Upload an image and run detection using trained weights.
    """
    try:
        content = await file.read()
        temp_image_path = f"temp_{file.filename}"
        with open(temp_image_path, 'wb') as f:
            f.write(content)

        detector = YoloDetector(weights_path=weights_path,
                                class_names_path=class_names_path, device=device)
        result = detector.detect_on_image(
            # Debugging
            image_path=temp_image_path, conf=conf, iou=iou, imgsz=imgsz, return_raw=debug)

        detections = result.get("detections", [])
        if target_class_name is not None:
            detections = [d for d in detections if d.get(
                "class_name") == target_class_name]
        if min_score is not None:
            detections = [d for d in detections if d.get(
                "confidence", 0.0) >= float(min_score)]
        if return_top and detections:
            detections = [
                max(detections, key=lambda d: d.get("confidence", 0.0))]
        result["detections"] = detections
        # Debugging end

        os.remove(temp_image_path)
        return result
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=500, detail=str(e))
    except Exception as e:
        # Ensure temp file is cleaned up on unexpected errors
        try:
            if os.path.exists(temp_image_path):
                os.remove(temp_image_path)
        except Exception:
            pass
        raise HTTPException(
            status_code=500, detail=f"Detection error: {str(e)}")


@app.post("/load-annotations")
def load_annotations_from_directory(directory_path: str = "cvat/obj_train_data"):
    """
    Load all YOLO annotation files from a directory
    """
    try:
        if not os.path.exists(directory_path):
            raise HTTPException(
                status_code=404, detail=f"Directory {directory_path} not found")

        txt_files = glob.glob(os.path.join(directory_path, "*.txt"))
        loaded_count = 0

        for txt_file in txt_files:
            try:
                annotation = YOLOAnnotation.from_txt_file(txt_file)
                annotations_cache[annotation.image_name] = annotation
                loaded_count += 1
            except Exception as e:
                print(f"Error loading {txt_file}: {e}")
                continue

        return {
            "message": f"Successfully loaded {loaded_count} annotation files",
            "loaded_files": list(annotations_cache.keys()),
            "total_annotations": sum(len(ann.bounding_boxes) for ann in annotations_cache.values())
        }

    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Error loading annotations: {str(e)}")


@app.get("/coordinates/{image_name}")
def get_coordinates(image_name: str):
    """
    Get normalized coordinates for a specific image
    """
    if image_name not in annotations_cache:
        raise HTTPException(
            status_code=404, detail=f"Image {image_name} not found in annotations")

    annotation = annotations_cache[image_name]
    return {
        "image_name": image_name,
        "bounding_boxes": [
            {
                "class_id": box.class_id,
                "x_center": box.x_center,
                "y_center": box.y_center,
                "width": box.width,
                "height": box.height,
                "yolo_format": box.to_yolo_format()
            }
            for box in annotation.bounding_boxes
        ]
    }


@app.get("/coordinates")
def get_all_coordinates():
    """
    Get coordinates for all loaded images
    """
    if not annotations_cache:
        raise HTTPException(
            status_code=404, detail="No annotations loaded. Use /load-annotations first")

    result = {}
    for image_name, annotation in annotations_cache.items():
        result[image_name] = {
            "bounding_boxes": [
                {
                    "class_id": box.class_id,
                    "x_center": box.x_center,
                    "y_center": box.y_center,
                    "width": box.width,
                    "height": box.height,
                    "yolo_format": box.to_yolo_format()
                }
                for box in annotation.bounding_boxes
            ]
        }

    return result


@app.get("/convert-pixels/{image_name}")
def convert_to_pixel_coordinates(
    image_name: str,
    image_width: int = 1920,
    image_height: int = 1080
):
    """
    Convert normalized coordinates to pixel coordinates for a specific image
    """
    if image_name not in annotations_cache:
        raise HTTPException(
            status_code=404, detail=f"Image {image_name} not found in annotations")

    annotation = annotations_cache[image_name]
    return {
        "image_name": image_name,
        "image_dimensions": {
            "width": image_width,
            "height": image_height
        },
        "bounding_boxes": [
            box.to_pixel_coordinates(image_width, image_height)
            for box in annotation.bounding_boxes
        ]
    }


@app.post("/upload-annotation")
async def upload_annotation_file(file: UploadFile = File(...)):
    """
    Upload a YOLO annotation file
    """
    if not file.filename.endswith('.txt'):
        raise HTTPException(
            status_code=400, detail="Only .txt files are supported")

    try:
        # Read the uploaded file content
        content = await file.read()
        content_str = content.decode('utf-8')

        # Create a temporary file path
        temp_path = f"temp_{file.filename}"

        # Write content to temporary file
        with open(temp_path, 'w') as f:
            f.write(content_str)

        # Load annotation
        annotation = YOLOAnnotation.from_txt_file(temp_path)
        annotations_cache[annotation.image_name] = annotation

        # Clean up temporary file
        os.remove(temp_path)

        return {
            "message": f"Successfully uploaded annotation for {annotation.image_name}",
            "image_name": annotation.image_name,
            "bounding_boxes_count": len(annotation.bounding_boxes),
            "bounding_boxes": [
                {
                    "class_id": box.class_id,
                    "x_center": box.x_center,
                    "y_center": box.y_center,
                    "width": box.width,
                    "height": box.height
                }
                for box in annotation.bounding_boxes
            ]
        }

    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Error processing uploaded file: {str(e)}")


@app.post("/create-annotation")
def create_annotation(
    image_name: str,
    bounding_boxes: List[Dict[str, Any]]
):
    """
    Create a new annotation with provided bounding boxes
    """
    try:
        boxes = []
        for box_data in bounding_boxes:
            box = BoundingBox(**box_data)
            boxes.append(box)

        annotation = YOLOAnnotation(image_name, boxes)
        annotations_cache[image_name] = annotation

        return {
            "message": f"Successfully created annotation for {image_name}",
            "image_name": image_name,
            "bounding_boxes_count": len(boxes)
        }

    except Exception as e:
        raise HTTPException(
            status_code=400, detail=f"Error creating annotation: {str(e)}")


@app.get("/annotation-stats")
def get_annotation_stats():
    """
    Get statistics about loaded annotations
    """
    if not annotations_cache:
        return {"message": "No annotations loaded"}

    total_images = len(annotations_cache)
    total_boxes = sum(len(ann.bounding_boxes)
                      for ann in annotations_cache.values())

    # Count class IDs
    class_counts = {}
    for annotation in annotations_cache.values():
        for box in annotation.bounding_boxes:
            class_counts[box.class_id] = class_counts.get(box.class_id, 0) + 1

    return {
        "total_images": total_images,
        "total_bounding_boxes": total_boxes,
        "average_boxes_per_image": total_boxes / total_images if total_images > 0 else 0,
        "class_distribution": class_counts,
        "loaded_images": list(annotations_cache.keys())
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
