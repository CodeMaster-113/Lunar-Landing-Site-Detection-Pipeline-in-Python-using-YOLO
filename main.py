import cv2
import numpy as np
import time
import json
import queue
import threading
from pathlib import Path
from ultralytics import YOLO

# ==============================================================================
# 1. ASYNCHRONOUS BACKGROUND WORKERS (NON-BLOCKING I/O)
# ==============================================================================

# Thread-safe queues for offloading disk I/O operations
save_queue = queue.Queue()
video_queue = queue.Queue()

def async_image_writer():
    """Background worker thread to save JPEG images to disk without delaying the main execution loop."""
    while True:
        item = save_queue.get()
        if item is None:  # Sentinel value to terminate thread
            break
        filepath, image = item
        cv2.imwrite(str(filepath), image)
        save_queue.task_done()

def async_video_writer():
    """Background worker thread to encode and write MP4 frames continuously."""
    while True:
        item = video_queue.get()
        if item is None:  # Sentinel value to terminate thread
            break
        writer, frame = item
        writer.write(frame)
        video_queue.task_done()

# Start non-blocking background threads
writer_thread = threading.Thread(target=async_image_writer, daemon=True)
video_thread = threading.Thread(target=async_video_writer, daemon=True)
writer_thread.start()
video_thread.start()

# ==============================================================================
# 2. MODEL & HARDWARE INITIALIZATION
# ==============================================================================

# Locate trained YOLO weights file
if Path("best.pt").exists():
    weights_path = "best.pt"
else:
    weights = sorted(Path("runs").rglob("best.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
    weights_path = str(weights[0])

# Load YOLO object detection model
trained_model = YOLO(weights_path)

# Prepare output folder for frame captures
output_dir = Path("saved_frames")
output_dir.mkdir(exist_ok=True)

# Video stream source and dimensions
cap = cv2.VideoCapture('moon-2.mp4')
frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# Initialize video writer configuration
out = cv2.VideoWriter('output.mp4', cv2.VideoWriter_fourcc(*'mp4v'), 30, (frame_w, frame_h))

class PipelineEvaluator:
    """Automated benchmarking utility to track processing latency and export FPS metrics."""
    def __init__(self):
        """Initialize arrays for runtime latency and frame metrics logging."""
        self.frame_latencies = []
        self.fps_history = []
        self.site_records = []

    def record_frame(self, latency_ms, site_coords, score, craters_count):
        """Log latency, selected target site coordinates, score, and crater counts per frame."""
        self.frame_latencies.append(latency_ms)
        if latency_ms > 0:
            self.fps_history.append(1000.0 / latency_ms)
        self.site_records.append({
            "site": site_coords,
            "score": float(score) if score else 0.0,
            "craters_detected": int(craters_count),
            "latency_ms": float(latency_ms)
        })

    def export_summary(self, filepath="benchmark_report.json"):
        """Calculate aggregate performance metrics and export to JSON file."""
        if not self.frame_latencies:
            return
        summary = {
            "total_frames_processed": len(self.frame_latencies),
            "mean_latency_ms": float(np.mean(self.frame_latencies)),
            "std_latency_ms": float(np.std(self.frame_latencies)),
            "p99_latency_ms": float(np.percentile(self.frame_latencies, 99)),
            "mean_fps": float(np.mean(self.fps_history)) if self.fps_history else 0.0
        }
        with open(filepath, "w") as f:
            json.dump(summary, f, indent=4)
        print(f"[EVALUATION] Benchmark saved to {filepath}")

evaluator = PipelineEvaluator()

# ==============================================================================
# 3. HYPERPARAMETERS, SPATIAL CLEARANCE & KALMAN FILTER STATE
# ==============================================================================

# Search and threshold hyperparameters
HISTORY_SIZE = 30           # Frame depth for rolling history buffer
DARKNESS_THRESHOLD = 45     # Minimum luminance threshold for valid ground
MAX_SLOPE_DEG = 12.0        # Maximum surface slope limit in degrees
GRID_STEP = 15              # Pixel stride for grid sampling
PATCH_RADIUS = 15           # Radius window for patch evaluation
YOLO_INTERVAL = 2           # Run inference every N frames to optimize throughput

CLEARANCE_DISTANCE_PX = int(frame_h * 0.30)
MIN_WAIT_FRAMES = 30        # Minimum frame cooldown between image captures
MAX_WAIT_FRAMES = 150       # Maximum frame wait time limit

# Minimum pixel clearance required between consecutive target saves
MIN_SPATIAL_CLEARANCE_PX = 120.0  
last_saved_pos = None             # Stores (x, y) coordinates of last saved site

# Trackers and state counters
area_history = []
site_history = []
hull_history = []

global_max_area = 0.0
frame_count = 0
last_zero_save_frame = -100
last_saved_frame = -MAX_WAIT_FRAMES
save_notification_counter = 0

# Kalman Filter setup (State vector: [x, y, v_x, v_y])
kalman = cv2.KalmanFilter(4, 2)
kalman.measurementMatrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], np.float32)
kalman.transitionMatrix = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], np.float32)
kalman.processNoiseCov = np.eye(4, dtype=np.float32) * 1e-1
kalman.measurementNoiseCov = np.eye(2, dtype=np.float32) * 1e-2
kalman_initialized = False

calculated_wait_frames = MAX_WAIT_FRAMES

# Inference cache storage across skipped frames
cached_boxes = []
cached_hull = None
cached_area = 0.0
cached_mask = None

# ==============================================================================
# 4. VECTORIZED TERRAIN ASSESSMENT (ZERO PYTHON LOOPS)
# ==============================================================================

def find_best_flat_light_site_vectorized(gray_img, search_mask=None, step=GRID_STEP):
    """
    Evaluates terrain suitability using global Sobel matrix operations and array indexing.

    Args:
        gray_img (ndarray): Grayscale input frame.
        search_mask (ndarray, optional): Binary mask indicating valid search area.
        step (int): Grid stride sampling step in pixels.

    Returns:
        tuple: ((best_x, best_y), best_score) or (None, 0.0) if no valid candidate found.
    """
    h, w = gray_img.shape[:2]
    
    # 1. Compute horizontal and vertical image intensity gradients
    grad_x = cv2.Sobel(gray_img, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray_img, cv2.CV_32F, 0, 1, ksize=3)

    # 2. Derive surface normal slope angle (in degrees) for all pixels simultaneously
    magnitude = np.sqrt(grad_x**2 + grad_y**2 + 1.0)
    nz = 1.0 / magnitude
    slope_deg = np.degrees(np.arccos(np.clip(nz, -1.0, 1.0)))

    # 3. Construct uniform evaluation grid coordinates
    y_indices = np.arange(PATCH_RADIUS, h - PATCH_RADIUS, step)
    x_indices = np.arange(PATCH_RADIUS, w - PATCH_RADIUS, step)
    grid_y, grid_x = np.meshgrid(y_indices, x_indices, indexing='ij')

    # 4. Extract luminance and slope values on grid intersections
    grid_luminance = gray_img[grid_y, grid_x]
    grid_slope = slope_deg[grid_y, grid_x]

    # 5. Filter grid points based on brightness, slope limits, and optional spatial mask
    valid_mask = (grid_luminance >= DARKNESS_THRESHOLD) & (grid_slope <= MAX_SLOPE_DEG)

    if search_mask is not None:
        grid_search_mask = search_mask[grid_y, grid_x]
        valid_mask &= (grid_search_mask > 0)

    if not np.any(valid_mask):
        return None, 0.0

    # 6. Rank candidate points by score ratio (luminance / slope)
    scores = grid_luminance / (grid_slope + 1.0)
    scores[~valid_mask] = -1.0

    # 7. Extract global maximum candidate coordinate
    best_idx = np.argmax(scores)
    best_score = float(scores.flat[best_idx])

    if best_score < 0:
        return None, 0.0

    best_y = int(grid_y.flat[best_idx])
    best_x = int(grid_x.flat[best_idx])

    return (best_x, best_y), best_score

# ==============================================================================
# 5. MAIN HIGH-SPEED PROCESSING LOOP
# ==============================================================================

while True:
    t_start = time.perf_counter()

    # Capture frame from video source
    ret, frame = cap.read()
    if not ret:
        print("End of video stream reached.")
        break

    frame_count += 1
    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    annotated_img = frame.copy()

    # --- INFERENCE & BOUNDING BOX CACHING (FRAME SKIPPING) ---
    if frame_count % YOLO_INTERVAL == 1 or YOLO_INTERVAL == 1:
        # Downscale frame to half resolution for low-latency inference
        small_frame = cv2.resize(frame, (frame_w // 2, frame_h // 2))
        
        results = trained_model.predict(
            source=small_frame,
            conf=0.30,
            iou=0.45,
            verbose=False
        )

        for r in results:
            # Scale bounding boxes back to original screen resolution
            boxes = r.boxes.xyxy.cpu().numpy() * 2.0
            cached_boxes = boxes
            num_craters = len(boxes)

            cached_mask = np.ones((frame_h, frame_w), dtype=np.uint8) * 255

            # Compute boundary masks based on detected crater count
            if num_craters == 0:
                cached_area = float(frame_w * frame_h)
                cached_hull = None
            elif num_craters == 1:
                x1, y1, x2, y2 = boxes[0]
                cached_area = float((x2 - x1) * (y2 - y1))
                cached_hull = None
            elif num_craters == 2:
                cx1, cy1 = int((boxes[0][0] + boxes[0][2]) / 2), int((boxes[0][1] + boxes[0][3]) / 2)
                cx2, cy2 = int((boxes[1][0] + boxes[1][2]) / 2), int((boxes[1][1] + boxes[1][3]) / 2)
                cached_area = float(np.pi * (np.sqrt((cx2 - cx1)**2 + (cy2 - cy1)**2) / 2)**2)
                cached_hull = None
            else:
                centers = np.array([[int((b[0] + b[2]) / 2), int((b[1] + b[3]) / 2)] for b in boxes], dtype=np.int32)
                cached_hull = cv2.convexHull(centers)
                cached_area = float(cv2.contourArea(cached_hull))
                cached_mask = np.zeros((frame_h, frame_w), dtype=np.uint8)
                cv2.drawContours(cached_mask, [cached_hull], -1, 255, -1)

    # Use cached bounding boxes and spatial masks
    boxes = cached_boxes
    num_craters = len(boxes)
    current_area = cached_area
    active_hull = cached_hull
    search_mask = cached_mask

    # Draw bounding boxes on annotated output frame
    for b in boxes:
        cv2.rectangle(annotated_img, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (255, 0, 0), 2)

    # --- VECTORIZED GRID SEARCH ---
    best_candidate, candidate_score = find_best_flat_light_site_vectorized(gray_frame, search_mask=search_mask)

    # Fallback search without hull mask if no site was found within the convex hull
    if best_candidate is None and num_craters >= 3:
        best_candidate, candidate_score = find_best_flat_light_site_vectorized(gray_frame, search_mask=None)

    # --- HISTORICAL ROLLING WINDOW ---
    if best_candidate is not None:
        area_history.append(current_area)
        site_history.append(best_candidate)
        hull_history.append(active_hull)

        # Maintain constant history window size
        if len(area_history) > HISTORY_SIZE:
            area_history.pop(0)
            site_history.pop(0)
            hull_history.pop(0)

        # Select candidate with the largest available safe area in history
        best_idx = int(np.argmax(area_history))
        target_x, target_y = site_history[best_idx]
        display_area = area_history[best_idx]
        active_hull = hull_history[best_idx]
    else:
        target_x, target_y = None, None

    # --- KALMAN SMOOTHING & SPATIAL DEDUPLICATION ---
    if target_x is not None and target_y is not None:
        measurement = np.array([[np.float32(target_x)], [np.float32(target_y)]])

        # Initialize Kalman state on first valid target
        if not kalman_initialized:
            kalman.statePre = np.array([[np.float32(target_x)], [np.float32(target_y)], [0.0], [0.0]], np.float32)
            kalman.statePost = kalman.statePre.copy()
            kalman_initialized = True

        # Predict and correct coordinates using Kalman Filter
        kalman.predict()
        estimated_state = kalman.correct(measurement)

        draw_x = int(estimated_state[0, 0])
        draw_y = int(estimated_state[1, 0])
        vx = float(estimated_state[2, 0])
        vy = float(estimated_state[3, 0])

        # Estimate target motion speed
        estimated_velocity = float(np.sqrt(vx**2 + vy**2))

        # Dynamically calculate frame delay based on estimated velocity
        if estimated_velocity > 0.5:
            calculated_wait_frames = int(CLEARANCE_DISTANCE_PX / estimated_velocity)
            calculated_wait_frames = max(MIN_WAIT_FRAMES, min(calculated_wait_frames, MAX_WAIT_FRAMES))
        else:
            calculated_wait_frames = MAX_WAIT_FRAMES

        # Draw safe area boundary convex hull overlay
        if active_hull is not None and len(active_hull) >= 3:
            overlay = annotated_img.copy()
            cv2.drawContours(overlay, [active_hull], -1, (0, 255, 0), -1)
            cv2.polylines(annotated_img, [active_hull], True, (0, 255, 0), 2, cv2.LINE_AA)
            cv2.addWeighted(overlay, 0.25, annotated_img, 0.75, 0, annotated_img)

        # Render target crosshair on target coordinates
        cv2.drawMarker(annotated_img, (draw_x, draw_y), (0, 0, 255), markerType=cv2.MARKER_CROSS, markerSize=22, thickness=2)
        cv2.circle(annotated_img, (draw_x, draw_y), 12, (0, 0, 255), 2)
        cv2.putText(annotated_img, "Predicted Landing Site", (draw_x - 75, draw_y - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

        # --- REPEAT SPOT / DUPLICATE CLICK PREVENTION ---
        spatial_clearance_met = True
        if last_saved_pos is not None:
            # Compute Euclidean distance from previous saved point
            dist_from_last = np.sqrt((draw_x - last_saved_pos[0])**2 + (draw_y - last_saved_pos[1])**2)
            if dist_from_last < MIN_SPATIAL_CLEARANCE_PX:
                spatial_clearance_met = False

        should_save = False
        save_reason = ""
        frames_since_last_save = frame_count - last_saved_frame

        # Validate temporal delay AND spatial distance criteria before queuing image saves
        if frames_since_last_save >= calculated_wait_frames and spatial_clearance_met:
            if num_craters == 0 and (frame_count - last_zero_save_frame) > calculated_wait_frames:
                should_save = True
                save_reason = f"zero_craters_frame_{frame_count}"
                last_zero_save_frame = frame_count
            elif num_craters > 0 and current_area > global_max_area and current_area > 1000:
                global_max_area = current_area
                should_save = True
                save_reason = f"landing_site_{int(current_area)}px_frame_{frame_count}"

        # Queue snapshot to non-blocking worker thread if save conditions are met
        if should_save:
            save_path = output_dir / f"{save_reason}.jpg"
            save_queue.put((save_path, annotated_img.copy()))
            print(f"[QUEUED SAVE] Frame: {frame_count} | Position: ({draw_x}, {draw_y}) | Path: {save_path}")
            last_saved_frame = frame_count
            last_saved_pos = (draw_x, draw_y)  # Update last saved position for spatial clearance
            save_notification_counter = 20

        status_text = f"Safe Area: {int(display_area)} sq px | Speed: {estimated_velocity:.1f} px/f"
        text_color = (0, 255, 0)
    else:
        kalman_initialized = False
        status_text = "Searching for Valid Site..."
        text_color = (0, 0, 255)

    # Calculate frame processing latency for benchmarking
    t_end = time.perf_counter()
    latency_ms = (t_end - t_start) * 1000.0
    evaluator.record_frame(latency_ms, (target_x, target_y), candidate_score, num_craters)

    # Display OSD text on video frame
    cv2.putText(annotated_img, status_text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, text_color, 2)
    cv2.putText(annotated_img, f"Wait Time: {calculated_wait_frames} frames | Latency: {latency_ms:.1f}ms", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

    # Display temporary "FRAME SAVED!" notification banner
    if save_notification_counter > 0:
        cv2.putText(annotated_img, "FRAME SAVED!", (frame_w - 200, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        save_notification_counter -= 1

    # Render frame to GUI window and queue frame write for output video
    cv2.imshow('Detected Craters', annotated_img)
    video_queue.put((out, annotated_img))

    # Exit loop on 'q' key press
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# ==============================================================================
# 6. CLEANUP & SHUTDOWN
# ==============================================================================
# Release hardware resources and close display windows
cap.release()
cv2.destroyAllWindows()

# Signal background threads to stop and wait for queues to drain completely
video_queue.put(None)
save_queue.put(None)
video_thread.join()
writer_thread.join()
out.release()

# Export final performance statistics JSON summary
evaluator.export_summary("benchmark_report.json")