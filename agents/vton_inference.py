# agents/vton_inference.py
import torch
import torch.nn.functional as F
from PIL import Image
import numpy as np
import os
import sys
from pathlib import Path

# 1. Find the absolute path to the VITON-HD folder
PROJECT_ROOT = Path(__file__).resolve().parent.parent
VITON_HD_PATH = str(PROJECT_ROOT / "VITON-HD")

# 2. Add this path to the list of places Python looks for modules
if VITON_HD_PATH not in sys.path:
    sys.path.append(VITON_HD_PATH)

# 3. Now, import directly from the 'models' package inside that folder
from models.networks import GMM, UnetGenerator, AliasGenerator

# ... rest of your code follows ...
# --- Global variables to hold the loaded models ---
gmm_model = None
seg_model = None
alias_model = None
device = "cuda" if torch.cuda.is_available() else "cpu"
# ----------------------------------------------------

def load_checkpoint(model, checkpoint_path):
    """Helper function to load model weights."""
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found at {checkpoint_path}")
    # Load checkpoint and handle potential key mismatches
    model_state_dict = model.state_dict()
    checkpoint_state_dict = torch.load(checkpoint_path, map_location=device)
    
    # Filter out unnecessary keys and load
    filtered_state_dict = {k: v for k, v in checkpoint_state_dict.items() if k in model_state_dict}
    model.load_state_dict(filtered_state_dict, strict=False)


def load_models():
    """Loads the GMM, SEG, and ALIAS models into memory."""
    global gmm_model, seg_model, alias_model
    
    if all(model is not None for model in [gmm_model, seg_model, alias_model]):
        print("VTON-HD models already loaded.")
        return

    print("Loading VTON-HD models (GMM, SEG, ALIAS)... This may take a moment.")
    
    # Define checkpoint paths
    checkpoints_dir = PROJECT_ROOT / "VITON-HD" / "checkpoints"
    
    # 1. Geometric Matching Module (GMM)
    gmm_model = GMM(num_input=7, num_stack=2)
    load_checkpoint(gmm_model, checkpoints_dir / "gmm_final.pth")
    gmm_model.to(device)
    gmm_model.eval()

    # 2. Segmentation Module (SEG)
    seg_model = UnetGenerator(4, 1, 6, ngf=64, norm_layer=torch.nn.InstanceNorm2d)
    load_checkpoint(seg_model, checkpoints_dir / "seg_final.pth")
    seg_model.to(device)
    seg_model.eval()

    # 3. ALIAS Generator Module
    alias_model = AliasGenerator(35, 3, ngf=64, norm_layer=torch.nn.InstanceNorm2d)
    load_checkpoint(alias_model, checkpoints_dir / "alias_final.pth")
    alias_model.to(device)
    alias_model.eval()
    
    print("VTON-HD models loaded successfully.")


def run_vton(user_image_pil, cloth_image_pil):
    """
    Main function to run the full virtual try-on pipeline.
    Returns a PIL Image of the final result.
    """
    if not all([gmm_model, seg_model, alias_model]):
        load_models()

    # --- Preprocessing ---
    # NOTE: The official VITON-HD requires many specific inputs like pose heatmaps,
    # segmentation masks, and agnostic person representations. Generating these
    # on-the-fly is a project in itself. For this hackathon-style walkthrough,
    # we create placeholder tensors to demonstrate the model's inference pipeline.
    # This is the main simplification; a production system would integrate
    # OpenPose and a real human parser here.
    width, height = 192, 256
    
    # Resize input images
    cloth = cloth_image_pil.resize((width, height), Image.BICUBIC).convert('RGB')
    
    # Convert to Tensors
    cloth_tensor = (torch.from_numpy(np.array(cloth)).permute(2, 0, 1).float() / 127.5 - 1.0).unsqueeze(0).to(device)
    
    # Create dummy/placeholder tensors for other required inputs
    agnostic_person_tensor = torch.randn(1, 3, height, width).to(device)
    pose_map_tensor = torch.randn(1, 1, height, width).to(device)
    person_head_tensor = torch.randn(1, 3, height, width).to(device)
    dense_pose_tensor = torch.randn(1, 1, height, width).to(device)
    agnostic_mask_tensor = torch.randn(1, 1, height, width).to(device)
    # --------------------------------------------------------------------

    # --- Run Inference ---
    with torch.no_grad():
        # 1. Warp the cloth with GMM
        gmm_input = torch.cat((agnostic_mask_tensor, dense_pose_tensor, person_head_tensor), 1)
        grid, _ = gmm_model(gmm_input, cloth_tensor, pose_map_tensor)
        warped_cloth = F.grid_sample(cloth_tensor, grid, padding_mode='border', align_corners=False)

        # 2. Get segmentation mask from SEG model
        seg_output = seg_model(agnostic_person_tensor)
        person_segmentation = torch.sigmoid(seg_output)

        # 3. Generate the final image with the ALIAS Generator
        alias_input = torch.cat([agnostic_person_tensor, warped_cloth, person_segmentation], 1)
        final_output_tensor = alias_model(alias_input)

    # --- Post-processing ---
    # Convert the output tensor back to a displayable PIL Image
    output_tensor_cpu = final_output_tensor.squeeze().cpu().permute(1, 2, 0)
    output_numpy = (output_tensor_cpu.numpy() + 1.0) * 127.5
    output_image = Image.fromarray(output_numpy.astype(np.uint8))
    
    return output_image