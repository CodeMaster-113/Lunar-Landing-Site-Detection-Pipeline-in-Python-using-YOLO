# Autonomous Lunar Landing Site Selection Pipeline

A real-time computer vision pipeline that detects craters in a video feed using a
custom-trained **YOLOv8** model, then evaluates the surrounding terrain to identify
and track a **safe, flat, well-lit landing site** — using vectorized slope/luminance
analysis, a convex-hull safe-zone estimate, and Kalman filtering for smooth target
tracking.

## Project Structure

| File | Purpose |
|---|---|
| `model.py` | Trains a YOLOv8 model on a custom crater dataset |
| `main.py` | Runs the trained model on a video feed, detects craters, computes a safe landing site, tracks it over time, and logs performance metrics |

> **Note:** `main.py` reads from a video file named `moon-2.mp4` (`cv2.VideoCapture('moon-2.mp4')`). This video is included **only to simulate/test the pipeline** — it is not a live camera feed. Replace it with your own footage or a real sensor input when moving beyond simulation.

## Requirements

- Python 3.9+
- A CUDA-capable GPU is recommended (the training script uses `device=0`)

Install dependencies:

```bash
pip install ultralytics opencv-python numpy
```

`ultralytics` will automatically pull in `torch`/`torchvision` if not already installed.

## Step-by-Step Usage

### 1. Prepare your dataset

Organize your crater dataset in YOLO format and create a `data.yaml` describing it, e.g.:

```
craters/
├── data.yaml
├── images/
│   ├── train/
│   └── val/
└── labels/
    ├── train/
    └── val/
```

`data.yaml` should point to these paths and list your class names (e.g. `crater`).

### 2. Train the model

Run the training script:

```bash
python model.py
```

This will:
- Load the base `yolov8n.pt` model
- Train for 100 epochs at 640px image size, batch size 16, on GPU (`device=0`)
- Save training runs/checkpoints under `runs/detect/train*/weights/` (Ultralytics' default output location), including `best.pt`

### 3. Provide a test video

Place a video file named **`moon-2.mp4`** in the same directory as `main.py`.

> This is the **simulation/test video** referenced in the code — used to validate the pipeline's crater detection and landing-site logic before deployment on real footage or a live feed.

### 4. Run the detection & landing-site pipeline

```bash
python main.py
```

On startup, `main.py` will automatically locate the best trained weights:
- Uses `best.pt` in the current directory if present
- Otherwise, searches `runs/` for the most recently modified `best.pt`

### 5. What happens during a run

- Reads frames from `moon-2.mp4`
- Runs YOLO inference every 2 frames (`YOLO_INTERVAL`) on a downscaled frame for speed, caching results in between
- Computes a convex hull around detected craters to define a safe search region
- Uses a vectorized Sobel-based slope + luminance scan to find the flattest, brightest valid landing candidate
- Smooths the selected target position with a Kalman filter and estimates its motion
- Dynamically adjusts save cooldown based on estimated target velocity
- Displays a live annotated window (`Detected Craters`) with bounding boxes, safe-zone overlay, and a crosshair on the predicted landing site
- Saves qualifying frames asynchronously to `saved_frames/`
- Writes the full annotated video asynchronously to `output.mp4`
- Press **`q`** to stop the run early

### 6. Outputs

After the run finishes (video ends or `q` is pressed):

| Output | Description |
|---|---|
| `saved_frames/*.jpg` | Snapshots saved when a new best landing site or a "zero craters" frame is detected |
| `output.mp4` | Full annotated output video |
| `benchmark_report.json` | Performance summary — mean/std/p99 latency and mean FPS across all processed frames |

## Key Tunable Parameters (in `main.py`)

| Parameter | Meaning |
|---|---|
| `DARKNESS_THRESHOLD` | Minimum luminance to count as valid ground |
| `MAX_SLOPE_DEG` | Maximum acceptable surface slope |
| `GRID_STEP` / `PATCH_RADIUS` | Grid sampling resolution for terrain scan |
| `YOLO_INTERVAL` | Run YOLO inference every N frames |
| `MIN_WAIT_FRAMES` / `MAX_WAIT_FRAMES` | Cooldown bounds between saved snapshots |
| `MIN_SPATIAL_CLEARANCE_PX` | Minimum pixel distance between consecutive saved sites |
