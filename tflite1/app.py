import time
import cv2
import onnxruntime as ort
import numpy as np
from fastapi import FastAPI, Request, UploadFile, File
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import sqlite3
import shutil
import os
from PIL import Image
import io
app = FastAPI()
camera = cv2.VideoCapture(0)

def generate_frames():
    while True:
        success, frame = camera.read()
        if not success:
            break

        # Resize to model size
        resized = cv2.resize(frame, (320, 320))
        img = resized.astype(np.float32) / 255.0
        img = np.transpose(img, (2, 0, 1))
        img = np.expand_dims(img, axis=0)

        outputs = session.run(None, {input_name: img})
        preds = outputs[0][0]   # remove batch dimension

        # confidence scores are last row (index 4)
        confidences = preds[4]

        conf = float(np.max(confidences))
        print("LIVE CONF:", conf)

        # Draw detection if confident
        if conf > 0.5:
            cv2.putText(frame, f"POTHOLE {conf:.2f}",
                        (50, 50),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0, 0, 255),
                        2)

        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
# ================== SETUP ==================
os.makedirs("static/uploads", exist_ok=True)

app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

# ================== DATABASE ==================
def init_db():
    conn = sqlite3.connect("database.db")
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS potholes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            image_path TEXT,
            detected_time TEXT,
            source_type TEXT,
            status TEXT DEFAULT 'Pending'
        )
    """)
    conn.commit()
    conn.close()

init_db()

# ================== LOAD ONNX MODEL ==================
print("Loading ONNX model...")
session = ort.InferenceSession("best.onnx", providers=['CPUExecutionProvider'])
input_name = session.get_inputs()[0].name
print("Model loaded successfully")

# ================== HOME PAGE ==================
@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

# ================== VIDEO UPLOAD & DETECTION ==================
@app.post("/upload/")
async def upload_video(file: UploadFile = File(...)):

    upload_path = f"static/uploads/{file.filename}"

    with open(upload_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    cap = cv2.VideoCapture(upload_path)

    detections = []
    frame_no = 0
    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps == 0:
        fps = 30

    confidence_threshold = 0.45 
    last_logged_time = -10

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_no += 1

        # 🔥 Check once per second  
        if frame_no % int(fps) != 0:
            continue

        # ================= PREPROCESS =================
        resized = cv2.resize(frame, (320, 320))
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        img = rgb.astype(np.float32) / 255.0
        img = np.transpose(img, (2, 0, 1))
        img = np.expand_dims(img, axis=0)

        # ================= INFERENCE =================
        outputs = session.run(None, {input_name: img})
        preds = outputs[0]

        # Remove batch dimension
        preds = preds[0]        # (5, 2100)

        # Transpose → (2100, 5)
        preds = preds.T

        # Extract confidence column
        conf_scores = preds[:, 4]

        max_conf = float(np.max(conf_scores))

        print("Frame:", frame_no, "Max confidence:", max_conf)

        # ================= FILTER =================
        if max_conf > confidence_threshold:

            seconds = frame_no / fps

            # 🔥 Cooldown (avoid repeated logs)
            if seconds - last_logged_time > 2:
                minutes = int(seconds // 60)
                sec = int(seconds % 60)
                timestamp = f"{minutes:02d}:{sec:02d}"

                detections.append(timestamp)
                last_logged_time = seconds

@app.get("/video-feed/")
def video_feed():
    return StreamingResponse(generate_frames(),
                             media_type='multipart/x-mixed-replace; boundary=frame')


@app.post("/verify-image/")
async def verify_image(file: UploadFile = File(...)):

    contents = await file.read()
    image = Image.open(io.BytesIO(contents))

    exif = image.getexif()

    img_np = np.array(image.convert("L"))

    std_dev = np.std(img_np)
    mean_val = np.mean(img_np)

    width, height = image.size

    ai_score = 0

    # Rule 1: No metadata
    if len(exif) == 0:
        ai_score += 1

    # Rule 2: Very smooth texture
    if std_dev < 25:
        ai_score += 1

    # Rule 3: Perfect square high resolution (common in AI)
    if width == height and width >= 512:
        ai_score += 1

    # Rule 4: Extremely centered brightness
    if 120 < mean_val < 135:
        ai_score += 1

    if ai_score >= 3:
        return {"status": "AI_GENERATED", "score": ai_score}
    else:
        return {"status": "REAL_IMAGE", "score": ai_score}

# ================== LIVE CAMERA DETECTION ==================
@app.get("/live-detect/")
def live_detect():

    start = time.time()

    success, frame = camera.read()
    if not success:
        return {"detected": False}

    conf = run_inference(frame)

    end = time.time()
    fps = 1 / (end - start)

    print(f"[LIVE] FPS: {fps:.2f} | Confidence: {conf:.3f}")

    if conf > 0.5:
        return {"detected": True, "confidence": conf}
    else:
        return {"detected": False}

    cap.release()

    return JSONResponse({"detections": detections})