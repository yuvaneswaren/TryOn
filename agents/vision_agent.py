# agents/vision_agent.py
import mediapipe as mp
import numpy as np
import cv2
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="Vision Agent")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
mp_holistic = mp.solutions.holistic

@app.post("/detect")
async def detect(file: UploadFile = File(...)):
    contents = await file.read()
    img = cv2.imdecode(np.frombuffer(contents, np.uint8), cv2.IMREAD_COLOR)
    h, w, _ = img.shape
    
    with mp_holistic.Holistic(static_image_mode=True, model_complexity=1) as holistic:
        results = holistic.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

    pose_points = {}
    if results.pose_landmarks:
        plm = results.pose_landmarks.landmark
        POSE = mp_holistic.PoseLandmark
        def lm(p): return [int(plm[p.value].x * w), int(plm[p.value].y * h)] if plm[p.value].visibility > 0.5 else None
        
        pose_points = {p.name.lower(): lm(p) for p in POSE}

    return {"img_width": w, "img_height": h, "pose": pose_points}