import os
# CPU optimization (important for laptop & Raspberry Pi)
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["VECLIB_MAXIMUM_THREADS"] = "4"
os.environ["NUMEXPR_NUM_THREADS"] = "4"

import cv2
import numpy as np
import onnxruntime as ort
import time

# ---------------- CONFIG ----------------
MODEL_PATH = "best.onnx"
INPUT_SIZE = 320          # Speed optimized
CONF_THRESHOLD = 0.4
NMS_THRESHOLD = 0.5
FRAME_SKIP = 2            # Process every 2nd frame
PERSIST_FRAMES = 8        # Anti-flicker memory

# ---------------- LOAD MODEL ----------------
session = ort.InferenceSession(MODEL_PATH)
input_name = session.get_inputs()[0].name

print("Model input shape:", session.get_inputs()[0].shape)

# ---------------- INPUT ----------------
print("Choose input:")
print("1 - Webcam")
print("2 - Video file")
choice = input("Enter choice (1 or 2): ").strip()

if choice == "1":
    cap = cv2.VideoCapture(0)
elif choice == "2":
    path = input("Enter full video path: ").strip()
    cap = cv2.VideoCapture(path)
else:
    exit()

# ---------------- LETTERBOX ----------------
def letterbox(img, new_shape=INPUT_SIZE, color=(114,114,114)):
    shape = img.shape[:2]  # h, w
    ratio = min(new_shape/shape[0], new_shape/shape[1])
    new_unpad = (int(round(shape[1]*ratio)), int(round(shape[0]*ratio)))

    dw = new_shape - new_unpad[0]
    dh = new_shape - new_unpad[1]
    dw /= 2
    dh /= 2

    img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)

    top, bottom = int(round(dh-0.1)), int(round(dh+0.1))
    left, right = int(round(dw-0.1)), int(round(dw+0.1))

    img = cv2.copyMakeBorder(img, top, bottom, left, right,
                             cv2.BORDER_CONSTANT, value=color)

    return img, ratio, dw, dh

# ---------------- PREPROCESS ----------------
def preprocess(frame):
    img, ratio, dw, dh = letterbox(frame, INPUT_SIZE)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0
    img = np.transpose(img, (2, 0, 1))
    img = np.expand_dims(img, axis=0)
    return img, ratio, dw, dh

print("▶ Running ONNX detection... Press Q to quit")

prev_time = 0
frame_count = 0
frame_id = 0

# Anti-flicker memory
last_boxes = []
last_seen = 0

# ---------------- MAIN LOOP ----------------
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1
    frame_id += 1

    # Frame skipping for speed
    if frame_count % FRAME_SKIP != 0:
        cv2.imshow("Pothole Detection (ONNX)", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        continue

    h, w = frame.shape[:2]
    start = time.time()

    inp, ratio, dw, dh = preprocess(frame)
    outputs = session.run(None, {input_name: inp})

    preds = outputs[0][0].T   # (8400, 85 typically)

    boxes = []
    scores = []

    # Decode predictions
    for pred in preds:
        conf = pred[4]
        if conf > CONF_THRESHOLD:
            x, y, bw, bh = pred[:4]

            x1 = x - bw/2
            y1 = y - bh/2
            x2 = x + bw/2
            y2 = y + bh/2

            # Reverse letterbox scaling
            x1 = int((x1 - dw) / ratio)
            y1 = int((y1 - dh) / ratio)
            x2 = int((x2 - dw) / ratio)
            y2 = int((y2 - dh) / ratio)

            boxes.append([x1, y1, x2-x1, y2-y1])
            scores.append(float(conf))

    current_boxes = []

    # Apply NMS
    if len(boxes) > 0:
        indices = cv2.dnn.NMSBoxes(boxes, scores,
                                   CONF_THRESHOLD, NMS_THRESHOLD)

        for i in indices.flatten():
            x, y, bw, bh = boxes[i]
            conf = scores[i]
            current_boxes.append((x, y, bw, bh, conf))

    # Update memory if detection exists
    if len(current_boxes) > 0:
        last_boxes = current_boxes
        last_seen = frame_id

    # Draw remembered boxes (anti-flicker)
    if frame_id - last_seen <= PERSIST_FRAMES:
        for (x, y, bw, bh, conf) in last_boxes:
            cv2.rectangle(frame, (x, y), (x+bw, y+bh), (0,255,0), 2)
            cv2.putText(frame, f"Pothole {conf:.2f}",
                        (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0,255,0), 2)

    end = time.time()

    latency = (end - start) * 1000
    fps = 1 / (end - prev_time) if prev_time else 0
    prev_time = end

    cv2.putText(frame,
                f"ONNX | FPS: {fps:.1f} | {latency:.1f} ms",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (0,0,255), 2)

    cv2.imshow("Pothole Detection (ONNX)", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
