## Note

Api server = yolo_api.py
Function = detector.py
Train epoch = main.py
Old module = coordinate.py

In yolo_api.py = @app.post("/detect/path") && @app.post("/detect/upload") is the module for auto image detection
The rest are old modules (detect coordinate in txt file, which is not our focus)

In detector.py = there are a lot of comments stating "logger/debuggin" because I created a lot of debugging code to debug.
I let it remain there because it is helpful for future debug.

### Start the API Server

```
uv run yolo_api.py
```

^ The server will start on `http://localhost:8000`

```
set YOLO_API_LOGLEVEL=DEBUG
```

^ If you want to run the server in debugging/logger mode

If you trained a model, set your default weights path (adjust if needed):

```
runs/detect/train/weights/best.pt
```

### Detection (Inference)

- `POST /detect/path` — Run detection on an existing image path

  - Query params:
    - `image_path`: Absolute or relative path to image
    - `weights_path` (optional): Defaults to `runs/detect/train/weights/best.pt`
    - `class_names_path` (optional): Path to `obj.names` if desired
    - `conf` (optional): Confidence threshold (default 0.25) = \*As of now, the conf is only 0.001 with 100 epoch so the training is quite weak
    - `device` (optional): e.g. "cpu", "cuda:0"

- `POST /detect/upload` — Upload an image to run detection
  - Form-data file field: `file` (image)
  - Same optional params as above

Both endpoints return a JSON with `detections` entries, each containing:

```
{
  "class_id": 0,
  "class_name": "login button",
  "confidence": 0.87,
  "bbox_pixel": {"x_min": 100, "y_min": 200, "x_max": 160, "y_max": 230, "width": 60, "height": 30, "x_center": 130, "y_center": 215},
  "bbox_normalized": {"x_center": 0.117211, "y_center": 0.626086, "width": 0.114286, "height": 0.026736}
}
```
