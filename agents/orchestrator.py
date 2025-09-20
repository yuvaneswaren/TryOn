# agents/orchestrator.py
import requests, json, io
from fastapi import FastAPI, File, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, JSONResponse

app = FastAPI(title="Orchestrator")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
VISION_URL, RENDER_URL = "http://localhost:8001/detect", "http://localhost:8002/render"

@app.post("/tryon")
async def tryon(file: UploadFile = File(...), product_type: str = Form(...)):
    img_bytes = await file.read()
    try:
        r_vision = requests.post(VISION_URL, files={'file': img_bytes}, timeout=15)
        r_vision.raise_for_status()
        keypoints = r_vision.json()
        
        r_render = requests.post(RENDER_URL, files={'file': img_bytes}, 
                                 data={'product_type': product_type, 'keypoints_json': json.dumps(keypoints)}, 
                                 timeout=30)
        r_render.raise_for_status()
        return StreamingResponse(io.BytesIO(r_render.content), media_type='image/png')
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)