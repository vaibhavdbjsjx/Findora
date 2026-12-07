"""
Detection used by the /detect endpoint.
Kavana (AI/ML) owns the model; Kavya's backend just calls detect().

- If best.pt (custom keys/wallet model) exists, it is used.
- Otherwise it falls back to yolov8n.pt and detects "cell phone"
  so the full pipeline can be tested before training is finished.
"""
import os
import cv2
import numpy as np
import mediapipe as mp
from ultralytics import YOLO

if os.path.exists("best.pt"):
    model = YOLO("best.pt")
    TARGETS = {"keys", "wallet"}
else:
    print("[detector] best.pt not found -> using yolov8n.pt and 'cell phone' for testing")
    model = YOLO("yolov8n.pt")
    TARGETS = {"cell phone"}

CONF = 0.4          # minimum confidence
HAND_MARGIN = 80    # pixels around the hand that count as "near"

hands = mp.solutions.hands.Hands(
    static_image_mode=True, max_num_hands=2, min_detection_confidence=0.5
)


def _near(box, hand, margin=HAND_MARGIN):
    x1, y1, x2, y2 = box
    hx1, hy1, hx2, hy2 = hand
    return not (x2 < hx1 - margin or x1 > hx2 + margin or
                y2 < hy1 - margin or y1 > hy2 + margin)


def detect(image_bytes):
    """Returns (detections, width, height). Each detection: {name, conf, box}."""
    frame = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("Could not decode image")
    h, w = frame.shape[:2]

    # 1. Hand areas
    res = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    hand_boxes = []
    for lm in (res.multi_hand_landmarks or []):
        xs = [p.x * w for p in lm.landmark]
        ys = [p.y * h for p in lm.landmark]
        hand_boxes.append((min(xs), min(ys), max(xs), max(ys)))

    # 2. Objects near a hand only
    out = []
    for b in model(frame, conf=CONF, verbose=False)[0].boxes:
        name = model.names[int(b.cls)]
        box = [round(v, 1) for v in b.xyxy[0].tolist()]
        if name in TARGETS and any(_near(box, hb) for hb in hand_boxes):
            out.append({"name": name, "conf": round(float(b.conf), 2), "box": box})
    return out, w, h
