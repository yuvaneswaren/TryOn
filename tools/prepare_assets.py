# tools/prepare_assets.py
import cv2
import numpy as np
from rembg import remove
from pathlib import Path
from skimage.measure import label, regionprops

def auto_crop(img_bgra):
    coords = cv2.findNonZero(img_bgra[:, :, 3])
    if coords is None: return img_bgra
    x, y, w, h = cv2.boundingRect(coords)
    return img_bgra[y:y+h, x:x+w]

def process_garment(in_path, out_path):
    print(f"Processing garment: {in_path.name}")
    with open(in_path, "rb") as f: img_bytes = f.read()
    img_bgra = cv2.imdecode(np.frombuffer(remove(img_bytes), np.uint8), cv2.IMREAD_UNCHANGED)
    cv2.imwrite(str(out_path), auto_crop(img_bgra))
    print(f"  -> Saved to {out_path.name}")

def process_loafers(in_path, out_left, out_right):
    print(f"Processing loafers: {in_path.name}")
    with open(in_path, "rb") as f: img_bytes = f.read()
    img_bgra = cv2.imdecode(np.frombuffer(remove(img_bytes), np.uint8), cv2.IMREAD_UNCHANGED)
    
    labeled_img = label(img_bgra[:, :, 3] > 10, connectivity=2, background=0)
    regions = sorted(regionprops(labeled_img), key=lambda r: r.area, reverse=True)

    if len(regions) >= 2:
        bbox1, bbox2 = regions[0].bbox, regions[1].bbox
        shoe1, shoe2 = auto_crop(img_bgra[bbox1[0]:bbox1[2], bbox1[1]:bbox1[3]]), auto_crop(img_bgra[bbox2[0]:bbox2[2], bbox2[1]:bbox2[3]])
        
        cv2.imwrite(str(out_left), shoe1 if bbox1[0] < bbox2[0] else shoe2)
        cv2.imwrite(str(out_right), shoe2 if bbox1[0] < bbox2[0] else shoe1)
        print(f"  -> Separated into {out_left.name} and {out_right.name}")
    else:
        cv2.imwrite(str(out_left), auto_crop(img_bgra))
        print(f"⚠️ Could not separate loafers, saved as single object.")

if __name__ == "__main__":
    PROJECT_ROOT = Path(__file__).resolve().parent.parent
    raw_dir = PROJECT_ROOT / "assets" / "raw"
    processed_dir = PROJECT_ROOT / "assets" / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)
    
    print("--- Starting Asset Preparation ---")
    for asset_path in raw_dir.glob("*.jpg"):
        fname = asset_path.stem.lower()
        if "loafers" in fname:
            process_loafers(asset_path, processed_dir / "shoe_left.png", processed_dir / "shoe_right.png")
        else:
            process_garment(asset_path, processed_dir / f"{asset_path.stem}.png")
    print("--- Asset Preparation Complete ---")