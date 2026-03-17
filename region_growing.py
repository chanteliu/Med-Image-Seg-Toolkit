import os, re
import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm
from skimage.segmentation import flood, find_boundaries
from skimage.morphology import remove_small_objects, remove_small_holes, binary_closing, disk, label

# ===================== Parameters =====================
root_dir = r"C:\Data\Input"               # Replace with actual path
save_overlay = True
one_indexed_coords = False                # Set True if coordinates start at 1

# Preprocessing
use_clahe = True
clahe_cliplimit = 2
gaussian_sigma = 1.2

# Region Growing
tol = 0.21                                # Tolerance for flood fill
connectivity = 2                          # 1=4-connected, 2=8-connected
roi_half_size = 256                       # Local window size to prevent leakage

# Post-processing
min_size = 200                            # Remove small objects
max_size = 1_000_000                      # Max size safeguard
morph_radius = 3                          # Closing radius
fill_small_holes_area = 0                 # Fill holes

# ======================================================

def parse_seed_from_filename(fname):
    """Parse seed (x, y) from filename integers."""
    name = os.path.basename(fname)
    name_wo_ext = os.path.splitext(name)[0]
    ints = re.findall(r'(?<![\d.])(\d+)(?![\d.])', name_wo_ext)
    if len(ints) < 2:
        return None
    x = int(ints[-2])
    y = int(ints[-1])
    if one_indexed_coords:
        x -= 1
        y -= 1
    return (x, y)

def load_gray(path):
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None: return None
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img

def apply_preprocess(gray):
    g = gray.copy()
    if use_clahe:
        clahe = cv2.createCLAHE(clipLimit=clahe_cliplimit, tileGridSize=(8,8))
        g = clahe.apply(g)
    if gaussian_sigma and gaussian_sigma > 0:
        k = max(3, int(round(gaussian_sigma * 6)) | 1)
        g = cv2.GaussianBlur(g, (k, k), sigmaX=gaussian_sigma)
    g = g.astype(np.float32) / 255.0
    return g

def crop_roi(img, seed_rc, half_size):
    r, c = seed_rc
    H, W = img.shape[:2]
    r0 = max(0, r - half_size); r1 = min(H, r + half_size + 1)
    c0 = max(0, c - half_size); c1 = min(W, c + half_size + 1)
    return img[r0:r1, c0:c1], (r0, c0), (r0, r1, c0, c1)

def largest_cc(mask):
    lab = label(mask)
    if lab.max() == 0: return mask
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    max_lab = sizes.argmax()
    return lab == max_lab

def postprocess_mask(mask_bool):
    m = mask_bool.copy()
    if min_size > 0:
        m = remove_small_objects(m, min_size=min_size)
    if fill_small_holes_area > 0:
        m = remove_small_holes(m, area_threshold=fill_small_holes_area)
    if morph_radius and morph_radius > 0:
        m = binary_closing(m, footprint=disk(morph_radius))
    if max_size and m.sum() > max_size:
        m = largest_cc(m)
    return m

def process_one_image(img_path):
    seed_xy = parse_seed_from_filename(img_path)
    if seed_xy is None: return {"path": img_path, "status": "NO_SEED"}
    
    gray = load_gray(img_path)
    if gray is None: return {"path": img_path, "status": "READ_FAIL"}

    x, y = seed_xy
    pre = apply_preprocess(gray)
    seed_rc = (y, x)

    # Region Growing (Flood Fill)
    if roi_half_size:
        roi, (r0, c0), _ = crop_roi(pre, seed_rc, roi_half_size)
        seed_rc_local = (seed_rc[0] - r0, seed_rc[1] - c0)
        mask_local = flood(roi, seed_rc_local, tolerance=tol, connectivity=connectivity)
        mask = np.zeros_like(pre, dtype=bool)
        mask[r0:r0+roi.shape[0], c0:c0+roi.shape[1]] = mask_local
    else:
        mask = flood(pre, seed_rc, tolerance=tol, connectivity=connectivity)

    mask_pp = postprocess_mask(mask)

    # Save
    out_path = os.path.splitext(img_path)[0] + "__mask.png"
    cv2.imwrite(out_path, (mask_pp.astype(np.uint8) * 255))
    
    return {"path": img_path, "status": "OK", "pixels": int(mask_pp.sum())}

# Main Loop
all_paths = []
for dirpath, _, filenames in os.walk(root_dir):
    for fn in filenames:
        if fn.lower().endswith(('.jpg', '.jpeg', '.png')):
            all_paths.append(os.path.join(dirpath, fn))

for p in tqdm(all_paths, desc="Region Growing"):
    process_one_image(p)

print("Done.")