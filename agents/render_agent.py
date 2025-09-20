# agents/render_agent.py
import cv2, numpy as np, io, json, math, os
from fastapi import FastAPI, File, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from PIL import Image
from pathlib import Path
try:
    from . import vton_inference
    VTON_AVAILABLE = True
except ImportError as e: # <-- Catch the error as 'e'
    print("\n--- !!! VTON-INFERENCE FAILED TO LOAD !!! ---")
    print(f"--- ERROR: {e} ---")
    print("--- The application will fall back to basic overlay mode. ---\n")
    VTON_AVAILABLE = False
    
app = FastAPI(title="Render Agent")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
USE_VTON = os.environ.get("USE_VTON", "0") == "1" and VTON_AVAILABLE
PROJECT_ROOT = Path(__file__).resolve().parent.parent
ASSET_DIR = PROJECT_ROOT / "assets" / "processed"
ASSET_MAP = {
    "tank-top": ASSET_DIR / "tank-top.png", "shirt": ASSET_DIR / "shirt.png",
    "sunglasses": ASSET_DIR / "sunglasses.png", "watch": ASSET_DIR / "watch.png",
    "shoes": {"left": ASSET_DIR / "shoe_left.png", "right": ASSET_DIR / "shoe_right.png"}
}

def distance(a, b):
    """Calculates the euclidean distance between two points (a and b)."""
    if a is None or b is None:
        return 0
    return math.hypot(a[0] - b[0], a[1] - b[1])

def overlay_png(bg_bgr, overlay_bgra, center, scale=1.0, angle_deg=0.0):
    """Overlays a transparent PNG onto a background image."""
    if overlay_bgra is None:
        return bg_bgr
        
    h_ov, w_ov = overlay_bgra.shape[:2]
    new_w = max(1, int(w_ov * scale))
    new_h = max(1, int(h_ov * scale))
    
    if new_w == 0 or new_h == 0:
        return bg_bgr
        
    ov_resized = cv2.resize(overlay_bgra, (new_w, new_h), interpolation=cv2.INTER_AREA)

    M = cv2.getRotationMatrix2D((new_w / 2, new_h / 2), angle_deg, 1.0)
    ov_rot = cv2.warpAffine(ov_resized, M, (new_w, new_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0,0,0,0))

    bg_h, bg_w = bg_bgr.shape[:2]
    x1, y1 = int(center[0] - new_w / 2), int(center[1] - new_h / 2)

    # Calculate the region of interest (ROI) on the background
    roi_x1, roi_y1 = max(0, x1), max(0, y1)
    roi_x2, roi_y2 = min(bg_w, x1 + new_w), min(bg_h, y1 + new_h)

    if roi_x1 >= roi_x2 or roi_y1 >= roi_y2:
        return bg_bgr

    # Calculate the corresponding slice of the overlay
    ov_x1, ov_y1 = max(0, -x1), max(0, -y1)
    ov_x2, ov_y2 = ov_x1 + (roi_x2 - roi_x1), ov_y1 + (roi_y2 - roi_y1)

    # Blend the images
    roi = bg_bgr[roi_y1:roi_y2, roi_x1:roi_x2].astype(float)
    ov_slice = ov_rot[ov_y1:ov_y2, ov_x1:ov_x2].astype(float)
    
    alpha = ov_slice[:, :, 3:] / 255.0
    foreground = ov_slice[:, :, :3]
    
    blended_roi = (foreground * alpha) + (roi * (1.0 - alpha))
    bg_bgr[roi_y1:roi_y2, roi_x1:roi_x2] = blended_roi.astype(np.uint8)
    
    return bg_bgr

@app.post("/render")
async def render(file: UploadFile = File(...), product_type: str = Form(...), keypoints_json: str = Form(...)):
    img_bytes = await file.read()
    img_arr = np.frombuffer(img_bytes, np.uint8)
    img_bgr = cv2.imdecode(img_arr, cv2.IMREAD_COLOR)

    keypoints = json.loads(keypoints_json)
    pose = keypoints.get("pose", {})
    out = img_bgr.copy()

    # --- Enhanced Debugging ---
    print("\n--- NEW RENDER REQUEST ---")
    print(f"Product Type: {product_type}")

    if product_type in ["tank-top", "shirt"]:
        print("-> Entering logic for SHIRT/TANK TOP.")
        left_sh, right_sh = pose.get("left_shoulder"), pose.get("right_shoulder")
        left_hip, right_hip = pose.get("left_hip"), pose.get("right_hip")

        if left_sh and right_sh and left_hip and right_hip:
            print("  -> All required landmarks were found.")
            asset_path = ASSET_MAP.get(product_type)
            
            # --- NEW DETAILED CHECKS ---
            if asset_path:
                print(f"  -> Trying to load asset from relative path: {asset_path}")
                print(f"  -> Checking absolute path: {asset_path.resolve()}")
                print(f"  -> Does Python see this file? {asset_path.exists()}") # Checks if file exists
            else:
                print("  -> ERROR: Product type not found in ASSET_MAP!")
                asset_path = Path() # Prevents crash

            if asset_path.exists():
                overlay = cv2.imread(str(asset_path), cv2.IMREAD_UNCHANGED)
                
                if overlay is None:
                    print("  -> !!! CRITICAL ERROR: OpenCV failed to read the image. The file might be corrupted or have an unsupported format.")
                else:
                    print(f"  -> Asset loaded successfully! Image Shape: {overlay.shape}, Dtype: {overlay.dtype}")
                    shoulders_mid = [(left_sh[0]+right_sh[0])//2, (left_sh[1]+right_sh[1])//2]
                    shoulder_dist = distance(left_sh, right_sh)
                    scale = (shoulder_dist * 1.3) / max(1, overlay.shape[1])
                    center = [shoulders_mid[0], shoulders_mid[1] + int(shoulder_dist * 0.7)]
                    out = overlay_png(out, overlay, center, scale=scale, angle_deg=0)
                    print("  -> Overlay applied.")
            else:
                print("  -> ERROR: The asset file does not exist at the specified path.")
        else:
             print("  -> SKIPPING OVERLAY: Not all required landmarks were found.")

    # ... (the rest of the file for watch, shoes, etc. remains the same) ...

    _, buf = cv2.imencode('.png', out)
    return StreamingResponse(io.BytesIO(buf.tobytes()), media_type="image/png")