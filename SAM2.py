import os
import cv2
import numpy as np
import torch
import re

from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

import hydra
from hydra.core.global_hydra import GlobalHydra

if GlobalHydra.instance().is_initialized():
    GlobalHydra.instance().clear()

CONFIG_DIR = r"C:\Users\Admin\Desktop\sam2-main\sam2\configs"
hydra.initialize_config_dir(config_dir=CONFIG_DIR, version_base="1.2")


SAM_CHECKPOINT = r"C:\Users\Admin\Desktop\models\sam2_hiera_base_plus.pt"

SAM_CONFIG = "sam2/sam2_hiera_b+.yaml"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

INPUT_DIR = r"C:\Users\Admin\Desktop\medsam"    
OUTPUT_MASK_DIR = r"C:\Users\Admin\Desktop\medsam_outputt\masks" 
OUTPUT_CONTOUR_DIR = r"C:\Users\Admin\Desktop\medsam_outputt\contours"
# ============================================

def get_seed_from_filename(filename):
    """ 1 32.4 32 299 475.png -> 299, 475"""
    match = re.search(r'(\d+)\s+(\d+)\.png$', filename, re.IGNORECASE)
    if match:
        return np.array([[int(match.group(1)), int(match.group(2))]])
    return None

def keep_largest_connected_component(mask):
       num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels <= 1:
        return mask
    largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    largest_mask = np.zeros_like(mask)
    largest_mask[labels == largest_label] = 255
    return largest_mask

def main():
    print(f" SAM 2 model (Base+) to {DEVICE}...")


    if DEVICE == "cuda":
        torch.autocast("cuda", dtype=torch.bfloat16).__enter__()
        if torch.cuda.get_device_properties(0).major >= 8:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True


    sam2_model = build_sam2(SAM_CONFIG, SAM_CHECKPOINT, device=DEVICE)
    predictor = SAM2ImagePredictor(sam2_model)
    print("SAM 2 done！...\n")

    success_count = 0

    for root, dirs, files in os.walk(INPUT_DIR):
        for filename in files:
            if not filename.lower().endswith(".png"):
                continue
                
            input_point = get_seed_from_filename(filename)
            if input_point is None:
                continue
                
            input_label = np.array([1]) # 1 
            
            img_path = os.path.join(root, filename)
            image = cv2.imread(img_path)
            if image is None:
                continue
                
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
           
            predictor.set_image(image_rgb)
            
          
            masks, scores, logits = predictor.predict(
                point_coords=input_point,
                point_labels=input_label,
                multimask_output=False,
            )
            
            
            mask_img = (masks[0] * 255).astype(np.uint8)
            
            
            mask_img = keep_largest_connected_component(mask_img)
            
            
            contours, _ = cv2.findContours(mask_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            contour_img = image.copy()
            cv2.drawContours(contour_img, contours, -1, (0, 0, 255), 2)
            
   
            rel_path = os.path.relpath(root, INPUT_DIR)
            
            save_mask_dir = os.path.join(OUTPUT_MASK_DIR, rel_path)
            os.makedirs(save_mask_dir, exist_ok=True)
            cv2.imwrite(os.path.join(save_mask_dir, filename), mask_img)
            
            save_contour_dir = os.path.join(OUTPUT_CONTOUR_DIR, rel_path)
            os.makedirs(save_contour_dir, exist_ok=True)
            cv2.imwrite(os.path.join(save_contour_dir, filename), contour_img)
            
            print(f"[+] success: {filename} | SAM 2  IoU: {scores[0]:.3f}")
            success_count += 1

    print(f"\n {success_count} ")

if __name__ == "__main__":
    main()