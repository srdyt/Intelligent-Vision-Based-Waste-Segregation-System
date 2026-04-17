"""
smart_bin.py
Event-driven smart garbage segregation system with busy-lock mechanism.

Architecture:
  ┌──────────────┐      ┌───────────────┐      ┌─────────────────┐
  │ Sensor Thread│─────▶│Inference Thread│─────▶│Servo Ctrl Thread│
  │  (detection) │      │ (ML classify) │      │ (actuate bin)   │
  └──────────────┘      └───────────────┘      └─────────────────┘

Key features vs camera.py:
  - Event-driven: only runs inference when sensor detects an object
  - Busy lock:    global `busy` flag prevents overlapping classifications
  - Single shot:  captures ONE frame per detection, runs model ONCE
  - Latest cmd:   if a new detection occurs while busy, queues it
  - Threaded:     sensor, inference, and servo run in separate threads
  - Sensor:       supports IR/ultrasonic (via Arduino) OR software-based
                  frame-difference detection as fallback

Serial protocol (Python → Arduino):
  'x' → General Waste servo
  'y' → Organic servo
  'z' → Recyclables servo
  'U' → Uncertain (no action)
"""

import os
import sys
import time
import csv
import threading
import collections
import cv2
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import numpy as np

# ============================================================
# Configuration — EDIT THESE AS NEEDED
# ============================================================
BASE_DIR = r"C:\Users\shayu\Desktop\GarbageNew"
MODEL_PATH = os.path.join(BASE_DIR, "garbage_classifier.pth")
LOG_PATH = os.path.join(BASE_DIR, "smart_bin_log.csv")

# Arduino serial settings
ARDUINO_ENABLED = True
ARDUINO_PORT = "COM5"
ARDUINO_BAUD = 9600
ARDUINO_ACK_TIMEOUT = 2.0      # Seconds to wait for ACK

# Camera settings
CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

# Inference settings
IMAGE_SIZE = 224
CONFIDENCE_THRESHOLD = 0.60     # Minimum confidence to actuate servo

# Servo timing
SERVO_OPEN_DURATION = 5.0       # Seconds the bin stays open

# Sensor settings
# Options: "software" (frame-difference detection via webcam)
#          "arduino"  (IR/ultrasonic sensor connected to Arduino)
SENSOR_MODE = "software"

# Software sensor: frame-difference thresholds
MOTION_THRESHOLD = 30           # Pixel intensity change to count as motion
MOTION_MIN_AREA = 5000          # Minimum contour area (pixels²) to trigger
MOTION_COOLDOWN = 2.0           # Seconds after detection before re-arming

# Arduino sensor: the character Arduino sends when object is detected
SENSOR_TRIGGER_CHAR = "D"      # Arduino sends 'D' when IR/ultrasonic triggers

# ROI (Region of Interest) — center box for classification
ROI_SCALE = 0.55

# Class names & serial commands
CLASSES = ["General_Waste", "Organic", "Recyclables"]
DISPLAY_NAMES = {
    "General_Waste": "General Waste",
    "Organic": "Organic",
    "Recyclables": "Recyclables",
}
SERIAL_COMMANDS = {
    "General_Waste": b"x",
    "Organic": b"y",
    "Recyclables": b"z",
    "Uncertain": b"U",
}

# Colours (BGR for OpenCV)
COLOR_GREEN = (0, 200, 0)
COLOR_YELLOW = (0, 220, 255)
COLOR_RED = (0, 0, 220)
COLOR_WHITE = (255, 255, 255)
COLOR_GRAY = (120, 120, 120)
COLOR_BG_DARK = (30, 30, 30)
COLOR_CYAN = (255, 200, 0)
COLOR_BLUE = (255, 100, 50)

CONFIDENCE_HIGH = 0.85
CONFIDENCE_MED = 0.60


# ============================================================
# Model Loading (same architecture as camera.py / train_model.py)
# ============================================================
def load_model(model_path, num_classes=3):
    """Load the trained MobileNetV2 model."""
    model = models.mobilenet_v2(weights=None)
    model.classifier[1] = nn.Linear(model.last_channel, num_classes)
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint.get("model_state_dict", checkpoint))
    model.eval()
    return model


# ============================================================
# Preprocessing (identical to camera.py)
# ============================================================
preprocess = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])


def predict_frame(model, frame, device, roi_box=None):
    """Run inference on a single BGR frame (or ROI crop).

    Returns (class_index, confidence, probabilities_array).
    """
    if roi_box is not None:
        x1, y1, x2, y2 = roi_box
        frame = frame[y1:y2, x1:x2]

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    tensor = preprocess(pil_img).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(tensor)
        probs = torch.softmax(outputs, dim=1).cpu().numpy()[0]

    pred_idx = int(np.argmax(probs))
    confidence = float(probs[pred_idx])
    class_name = CLASSES[pred_idx]

    return class_name, confidence, probs


# ============================================================
# ROI Computation
# ============================================================
def compute_roi(frame_w, frame_h, scale):
    """Compute center ROI box coordinates."""
    roi_w = int(frame_w * scale)
    roi_h = int(frame_h * scale)
    x1 = (frame_w - roi_w) // 2
    y1 = (frame_h - roi_h) // 2
    x2 = x1 + roi_w
    y2 = y1 + roi_h
    return x1, y1, x2, y2


# ============================================================
# Arduino Serial (with ACK) — same as camera.py
# ============================================================
def init_serial(port, baud):
    """Initialize serial connection to Arduino."""
    try:
        import serial
        ser = serial.Serial(port, baud, timeout=1)
        time.sleep(2)  # Wait for Arduino to reset
        ser.reset_input_buffer()
        print(f"[SERIAL] Connected to Arduino on {port} at {baud} baud")
        return ser
    except ImportError:
        print("[SERIAL] pyserial not installed. Run: pip install pyserial")
        return None
    except Exception as e:
        print(f"[SERIAL] Failed to connect to {port}: {e}")
        return None


def send_command(ser, class_name):
    """Send command byte to Arduino and wait for ACK."""
    if ser is None:
        print(f"[SERIAL] (simulated) Would send command for: {class_name}")
        return True
    cmd = SERIAL_COMMANDS.get(class_name, b"U")
    try:
        ser.reset_input_buffer()
        ser.write(cmd)
        print(f"[SERIAL] Sent: {cmd.decode()}", end="")

        start = time.time()
        while (time.time() - start) < ARDUINO_ACK_TIMEOUT:
            if ser.in_waiting > 0:
                response = ser.read(ser.in_waiting).decode(errors="ignore").strip()
                if "A" in response or "Opening" in response:
                    print(f" → ACK received")
                    return True
            time.sleep(0.05)

        print(f" → No ACK (timeout {ARDUINO_ACK_TIMEOUT}s)")
        return False
    except Exception as e:
        print(f"\n[SERIAL] Write error: {e}")
        try:
            logger.log("connection", "Disconnected", 0.0, [0,0,0])
        except:
            pass
        return False


# ============================================================
# CSV Logger
# ============================================================
class InferenceLogger:
    """Logs every prediction event to a CSV file."""

    def __init__(self, log_path):
        self.log_path = log_path
        self._lock = threading.Lock()
        file_exists = os.path.exists(log_path)
        self.file = open(log_path, "a", newline="")
        self.writer = csv.writer(self.file)
        if not file_exists:
            self.writer.writerow([
                "timestamp", "event", "predicted_class", "confidence",
                "prob_general_waste", "prob_organic", "prob_recyclables",
                "command_sent", "ack_received", "was_queued"
            ])

    def log(self, event, class_name, confidence, probs,
            command_sent=False, ack_received=False, was_queued=False):
        with self._lock:
            self.writer.writerow([
                time.strftime("%Y-%m-%d %H:%M:%S"),
                event, class_name, f"{confidence:.4f}",
                f"{probs[0]:.4f}", f"{probs[1]:.4f}", f"{probs[2]:.4f}",
                command_sent, ack_received, was_queued,
            ])
            self.file.flush()

    def close(self):
        with self._lock:
            self.file.close()


# ============================================================
# Overlay Drawing (enhanced for event-driven mode)
# ============================================================
def draw_overlay(frame, state, roi_box, class_name=None, confidence=0.0,
                 probs=None, busy=False, latest_cmd=None):
    """Draw the full HUD overlay on the camera frame."""
    h, w = frame.shape[:2]

    # ---- ROI Box ----
    x1, y1, x2, y2 = roi_box
    roi_color = COLOR_CYAN if not busy else COLOR_RED
    cv2.rectangle(frame, (x1, y1), (x2, y2), roi_color, 2)
    roi_label = "Place item here" if not busy else "BUSY — please wait"
    cv2.putText(frame, roi_label, (x1 + 8, y1 - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, roi_color, 1, cv2.LINE_AA)

    # ---- Top bar (semi-transparent) ----
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 100), COLOR_BG_DARK, -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

    # ---- State indicator ----
    if state == "idle":
        color = COLOR_GREEN
        status_text = "READY — Waiting for object"
        main_text = "Idle"
    elif state == "detecting":
        color = COLOR_YELLOW
        status_text = "OBJECT DETECTED — Classifying..."
        main_text = "Detecting"
    elif state == "busy":
        color = COLOR_RED
        if class_name:
            display_name = DISPLAY_NAMES.get(class_name, class_name)
            conf_pct = f"{confidence * 100:.1f}%"
            main_text = f"{display_name} ({conf_pct})"
        else:
            main_text = "Processing..."
        status_text = "BUSY — Servo active"
    elif state == "uncertain":
        color = COLOR_YELLOW
        status_text = "LOW CONFIDENCE — No action taken"
        main_text = "Uncertain"
    else:
        color = COLOR_GRAY
        status_text = state
        main_text = ""

    # Main prediction text
    cv2.putText(frame, main_text, (15, 38),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2, cv2.LINE_AA)

    # Status badge
    cv2.putText(frame, status_text, (15, 65),
                cv2.FONT_HERSHEY_SIMPLEX, 0.50, COLOR_WHITE, 1, cv2.LINE_AA)

    # ---- Per-class confidence bars (only when we have predictions) ----
    if probs is not None:
        bar_y = 82
        bar_max_w = w - 30
        for i, cls_name in enumerate(CLASSES):
            prob = probs[i]
            bar_color = (COLOR_GREEN if cls_name == class_name
                         and confidence >= CONFIDENCE_MED else COLOR_GRAY)
            bar_w = int(prob * bar_max_w * 0.4)
            short_name = DISPLAY_NAMES.get(cls_name, cls_name)[:12]
            label_x = 15
            bar_x = 140
            cv2.putText(frame, short_name, (label_x, bar_y + i * 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, COLOR_WHITE, 1, cv2.LINE_AA)
            cv2.rectangle(frame, (bar_x, bar_y + i * 18 - 10),
                          (bar_x + bar_w, bar_y + i * 18 - 2), bar_color, -1)
            cv2.putText(frame, f"{prob*100:.0f}%",
                        (bar_x + bar_w + 5, bar_y + i * 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.3, COLOR_WHITE, 1, cv2.LINE_AA)

    # ---- Busy / Queue indicator ----
    if busy:
        cv2.putText(frame, "[LOCKED]", (w - 120, 38),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLOR_RED, 2, cv2.LINE_AA)
    if latest_cmd:
        cv2.putText(frame, f"Queued: {DISPLAY_NAMES.get(latest_cmd, latest_cmd)}",
                    (w - 250, 65),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLOR_CYAN, 1, cv2.LINE_AA)

    # ---- Top colour indicator bar ----
    cv2.rectangle(frame, (0, 0), (w, 4), color, -1)

    # ---- Border ----
    cv2.rectangle(frame, (2, 2), (w - 2, h - 2), color, 2)

    return frame


# ============================================================
# Software-Based Object Detection (frame differencing)
# ============================================================
class MotionDetector:
    """Detects objects placed in the ROI using frame differencing.

    When the scene in the ROI changes significantly and then stabilises,
    we consider that an object has been placed.
    """

    def __init__(self, roi_box, threshold=MOTION_THRESHOLD,
                 min_area=MOTION_MIN_AREA, cooldown=MOTION_COOLDOWN):
        self.roi_box = roi_box
        self.threshold = threshold
        self.min_area = min_area
        self.cooldown = cooldown

        self._bg_frame = None
        self._last_trigger_time = 0
        self._stable_count = 0
        self._motion_detected = False
        self._STABLE_FRAMES_REQUIRED = 8   # frames of stability after motion

    def update(self, frame):
        """Process a new frame. Returns True if an object-placement event
        is detected (motion followed by stabilisation)."""
        x1, y1, x2, y2 = self.roi_box
        roi = frame[y1:y2, x1:x2]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (21, 21), 0)

        # Cooldown check
        if (time.time() - self._last_trigger_time) < self.cooldown:
            self._bg_frame = gray.copy()
            return False

        # Initialise background on first frame
        if self._bg_frame is None:
            self._bg_frame = gray.copy()
            return False

        # Compute frame difference
        delta = cv2.absdiff(self._bg_frame, gray)
        thresh = cv2.threshold(delta, self.threshold, 255, cv2.THRESH_BINARY)[1]
        thresh = cv2.dilate(thresh, None, iterations=2)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL,
                                        cv2.CHAIN_APPROX_SIMPLE)

        # Check if significant motion exists
        significant_motion = any(
            cv2.contourArea(c) > self.min_area for c in contours
        )

        if significant_motion:
            self._motion_detected = True
            self._stable_count = 0
        elif self._motion_detected:
            # Motion stopped — start counting stable frames
            self._stable_count += 1
            if self._stable_count >= self._STABLE_FRAMES_REQUIRED:
                # Object is placed and scene is stable → trigger!
                self._motion_detected = False
                self._stable_count = 0
                self._last_trigger_time = time.time()
                self._bg_frame = gray.copy()
                return True

        # Slowly update background (learning rate)
        cv2.accumulateWeighted(
            gray.astype(np.float32),
            self._bg_frame.astype(np.float32),
            0.02
        )

        return False

    def reset_background(self):
        """Force a background reset (e.g., after bin closes)."""
        self._bg_frame = None
        self._motion_detected = False
        self._stable_count = 0


# ============================================================
# Servo Controller Thread
# ============================================================
class ServoController:
    """Manages the busy lock and executes servo open/wait/close sequences
    in a dedicated thread. Supports latest_command override."""

    def __init__(self, ser, logger):
        self.ser = ser
        self.logger = logger

        # --- Shared state (protected by lock) ---
        self._lock = threading.Lock()
        self._busy = False
        self._latest_command = None      # (class_name, confidence, probs)
        self._current_command = None     # Currently executing command info

        # Event to signal new work
        self._work_event = threading.Event()

        # Daemon thread for servo execution
        self._thread = threading.Thread(target=self._run, daemon=True,
                                         name="ServoController")
        self._thread.start()

    # ---- Public API (called from other threads) ----

    @property
    def busy(self):
        with self._lock:
            return self._busy

    @property
    def current_command(self):
        with self._lock:
            return self._current_command

    @property
    def latest_command(self):
        with self._lock:
            return self._latest_command[0] if self._latest_command else None

    def submit(self, class_name, confidence, probs):
        """Submit a classification result for servo actuation.

        If not busy, begins execution immediately.
        If busy, overwrites `latest_command` for deferred execution.
        """
        with self._lock:
            if not self._busy:
                # Start execution
                self._busy = True
                self._current_command = (class_name, confidence, probs)
                self._work_event.set()
                print(f"[SERVO] Accepted: {class_name} ({confidence*100:.1f}%)")
                return "accepted"
            else:
                # System is busy — queue as latest command (overwrite)
                old = self._latest_command
                self._latest_command = (class_name, confidence, probs)
                if old:
                    print(f"[SERVO] Overwriting queued command: "
                          f"{old[0]} → {class_name}")
                else:
                    print(f"[SERVO] Queued (busy): {class_name} "
                          f"({confidence*100:.1f}%)")
                return "queued"

    # ---- Internal execution loop (runs in dedicated thread) ----

    def _run(self):
        """Main servo control loop — waits for work, executes, checks queue."""
        while True:
            self._work_event.wait()
            self._work_event.clear()

            while True:
                # Get the command to execute
                with self._lock:
                    cmd = self._current_command
                    if cmd is None:
                        self._busy = False
                        break

                class_name, confidence, probs = cmd
                self._execute(class_name, confidence, probs)

                # After execution, check for a queued latest_command
                with self._lock:
                    if self._latest_command is not None:
                        self._current_command = self._latest_command
                        self._latest_command = None
                        print(f"[SERVO] Executing queued command: "
                              f"{self._current_command[0]}")
                    else:
                        self._current_command = None
                        self._busy = False
                        print("[SERVO] Idle — ready for next detection")
                        break

    def _execute(self, class_name, confidence, probs):
        """Execute one servo cycle: open → wait → close."""
        display = DISPLAY_NAMES.get(class_name, class_name)
        print(f"\n{'='*50}")
        print(f"[SERVO] Opening bin: {display}")
        print(f"        Confidence: {confidence*100:.1f}%")
        print(f"{'='*50}")

        # 1. Send open command to Arduino
        ack = send_command(self.ser, class_name)
        self.logger.log(
            "servo_open", class_name, confidence, probs,
            command_sent=True, ack_received=ack
        )

        # 2. Keep bin open for SERVO_OPEN_DURATION seconds
        #    (check periodically so we remain responsive)
        open_start = time.time()
        while (time.time() - open_start) < SERVO_OPEN_DURATION:
            time.sleep(0.25)

        # 3. The Arduino auto-closes after its own OPEN_DURATION_MS,
        #    but we can also send a close signal if needed.
        #    For now, we rely on Arduino's auto-close (5s matches).
        print(f"[SERVO] Bin closed: {display}")
        self.logger.log("servo_close", class_name, confidence, probs)


# ============================================================
# Main Application
# ============================================================
def main():
    # ---- Device ----
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device: {device}")

    # ---- Load Model ----
    print(f"[INFO] Loading model from {MODEL_PATH}...")
    if not os.path.exists(MODEL_PATH):
        print(f"[ERROR] Model file not found: {MODEL_PATH}")
        print("        Run train_model.py first to generate the model.")
        return
    model = load_model(MODEL_PATH).to(device)
    print("[INFO] Model loaded successfully.")

    # ---- Arduino Serial ----
    ser = None
    if ARDUINO_ENABLED:
        ser = init_serial(ARDUINO_PORT, ARDUINO_BAUD)

# ---- Logger ----
    logger = InferenceLogger(LOG_PATH)
    print(f"[INFO] Logging to {LOG_PATH}")

# 🔥 NEW: Log connection status
    if ser is not None:
        logger.log("connection", "Connected", 1.0, [0,0,0])
    else:
        logger.log("connection", "Disconnected", 0.0, [0,0,0])
            
            

    # ---- Logger ----
    logger = InferenceLogger(LOG_PATH)
    print(f"[INFO] Logging to {LOG_PATH}")

    # ---- Servo Controller (threaded) ----
    servo_ctrl = ServoController(ser, logger)

    # ---- Camera ----
    print(f"[INFO] Opening camera (index {CAMERA_INDEX})...")
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print("[ERROR] Failed to open camera.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    roi_box = compute_roi(actual_w, actual_h, ROI_SCALE)

    print(f"[INFO] Camera: {actual_w}x{actual_h}, ROI: {roi_box}")

    # ---- Sensor ----
    if SENSOR_MODE == "software":
        detector = MotionDetector(roi_box)
        print("[INFO] Sensor mode: SOFTWARE (frame-difference detection)")
    else:
        detector = None
        print("[INFO] Sensor mode: ARDUINO (waiting for trigger character)")

    print(f"\n{'='*55}")
    print("  SMART BIN — Event-Driven Garbage Segregation System")
    print(f"{'='*55}")
    print("  Controls:")
    print("    q — Quit")
    print("    r — Reset motion detector background")
    print("    t — Manual trigger (simulate sensor)")
    print(f"{'='*55}\n")

    # ---- State for display ----
    display_state = "idle"
    last_class = None
    last_conf = 0.0
    last_probs = None
    state_timer = 0               # time when state was set
    fps_history = collections.deque(maxlen=60)

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("[WARN] Frame read failed. Retrying...")
                time.sleep(0.1)
                continue

            t_start = time.time()
            triggered = False

            # ---- Sensor Detection ----
            if SENSOR_MODE == "software":
                triggered = detector.update(frame)
            elif SENSOR_MODE == "arduino" and ser is not None:
                # Check if Arduino sent a trigger character
                if ser.in_waiting > 0:
                    data = ser.read(ser.in_waiting).decode(errors="ignore")
                    if SENSOR_TRIGGER_CHAR in data:
                        triggered = True

            # ---- Manual trigger via keyboard (always available) ----
            # (handled below in key processing, sets `triggered`)

            # ---- Handle trigger event ----
            if triggered:
                print("\n[SENSOR] Object detected!")
                logger.log("detection", "N/A", 0.0, [0, 0, 0])

                if not servo_ctrl.busy:
                    display_state = "detecting"
                    state_timer = time.time()

                    # Capture single frame and classify
                    class_name, confidence, probs = predict_frame(
                        model, frame, device, roi_box
                    )
                    print(f"[MODEL]  Prediction: {class_name} "
                          f"({confidence*100:.1f}%)")

                    last_class = class_name
                    last_conf = confidence
                    last_probs = probs

                    if confidence >= CONFIDENCE_THRESHOLD:
                        # Submit to servo controller
                        result = servo_ctrl.submit(class_name, confidence, probs)
                        logger.log(
                            "classification", class_name, confidence, probs,
                            command_sent=(result == "accepted"),
                            was_queued=(result == "queued")
                        )
                        display_state = "busy"
                        state_timer = time.time()
                    else:
                        print(f"[MODEL]  Below threshold "
                              f"({CONFIDENCE_THRESHOLD*100:.0f}%) — no action")
                        logger.log("uncertain", class_name, confidence, probs)
                        display_state = "uncertain"
                        state_timer = time.time()

                    # Reset background after classification so next object
                    # is compared against the new baseline
                    if detector:
                        detector.reset_background()

                else:
                    # System is busy — run inference anyway for latest_command
                    print("[LOCK]   System busy — running inference for queue")
                    class_name, confidence, probs = predict_frame(
                        model, frame, device, roi_box
                    )
                    print(f"[MODEL]  Queued prediction: {class_name} "
                          f"({confidence*100:.1f}%)")

                    last_class = class_name
                    last_conf = confidence
                    last_probs = probs

                    if confidence >= CONFIDENCE_THRESHOLD:
                        servo_ctrl.submit(class_name, confidence, probs)
                        logger.log(
                            "queued", class_name, confidence, probs,
                            was_queued=True
                        )

                    if detector:
                        detector.reset_background()

            # ---- Update display state based on servo controller ----
            if display_state == "busy" and not servo_ctrl.busy:
                display_state = "idle"
                state_timer = time.time()
            elif display_state == "uncertain":
                if (time.time() - state_timer) > 3.0:
                    display_state = "idle"

            # ---- Draw overlay ----
            frame = draw_overlay(
                frame,
                state=display_state,
                roi_box=roi_box,
                class_name=last_class if display_state in ("busy", "uncertain") else None,
                confidence=last_conf if display_state in ("busy", "uncertain") else 0.0,
                probs=last_probs if display_state in ("busy", "uncertain", "detecting") else None,
                busy=servo_ctrl.busy,
                latest_cmd=servo_ctrl.latest_command,
            )

            # ---- FPS ----
            t_elapsed = time.time() - t_start
            fps = 1.0 / max(t_elapsed, 0.001)
            fps_history.append(fps)
            avg_fps = sum(fps_history) / len(fps_history)
            cv2.putText(frame, f"FPS: {avg_fps:.0f}",
                        (actual_w - 110, actual_h - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLOR_WHITE, 1,
                        cv2.LINE_AA)

            # ---- Show ----
            cv2.imshow("Smart Bin — Press Q to Quit", frame)

            # ---- Key handling ----
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("r"):
                if detector:
                    detector.reset_background()
                print("[INFO] Motion detector background reset.")
            elif key == ord("t"):
                # Manual trigger — simulate sensor detection
                print("\n[MANUAL] Trigger simulated via keyboard")
                if not servo_ctrl.busy:
                    display_state = "detecting"
                    state_timer = time.time()
                    class_name, confidence, probs = predict_frame(
                        model, frame, device, roi_box
                    )
                    print(f"[MODEL]  Prediction: {class_name} "
                          f"({confidence*100:.1f}%)")
                    last_class = class_name
                    last_conf = confidence
                    last_probs = probs

                    if confidence >= CONFIDENCE_THRESHOLD:
                        servo_ctrl.submit(class_name, confidence, probs)
                        logger.log(
                            "manual_trigger", class_name, confidence, probs,
                            command_sent=True
                        )
                        display_state = "busy"
                    else:
                        logger.log("manual_uncertain", class_name,
                                   confidence, probs)
                        display_state = "uncertain"
                    state_timer = time.time()
                    if detector:
                        detector.reset_background()
                else:
                    print("[LOCK]   Busy — manual trigger queued")
                    class_name, confidence, probs = predict_frame(
                        model, frame, device, roi_box
                    )
                    last_class = class_name
                    last_conf = confidence
                    last_probs = probs
                    if confidence >= CONFIDENCE_THRESHOLD:
                        servo_ctrl.submit(class_name, confidence, probs)

    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user.")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        logger.close()
        if ser is not None:
            ser.close()
            print("[SERIAL] Connection closed.")
        print("[INFO] Smart Bin shut down.")


if __name__ == "__main__":
    main()
