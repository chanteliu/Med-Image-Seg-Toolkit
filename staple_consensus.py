import os, csv
import numpy as np
import SimpleITK as sitk

# Config
EXPERT1_ROOT = r"C:\Data\Reader1"
EXPERT2_ROOT = r"C:\Data\Reader2"
OUT_BIN_ROOT = r"C:\Data\STAPLE_Consensus"
THRESH = 0.5   # Probability threshold for binary consensus

def ensure_dir(path): os.makedirs(path, exist_ok=True)

def read_img(path):
    img = sitk.ReadImage(path)
    arr = sitk.GetArrayFromImage(img)
    return img, arr

def resample_like(moving_img, reference_img):
    """Resample moving_img to match reference_img geometry."""
    return sitk.Resample(
        moving_img, reference_img, sitk.Transform(),
        sitk.sitkNearestNeighbor, reference_img.GetOrigin(),
        reference_img.GetSpacing(), reference_img.GetDirection(),
        0, moving_img.GetPixelID()
    )

ensure_dir(OUT_BIN_ROOT)

for root, _, files in os.walk(EXPERT1_ROOT):
    for fname in files:
        if not fname.endswith(".nii.gz"): continue

        p1 = os.path.join(root, fname)
        rel = os.path.relpath(p1, EXPERT1_ROOT)
        p2 = os.path.join(EXPERT2_ROOT, rel)

        if not os.path.exists(p2): continue

        m1, _ = read_img(p1)
        m2, _ = read_img(p2)

        # Ensure geometry match
        if m1.GetSize() != m2.GetSize():
            m2 = resample_like(m2, m1)

        # Compute STAPLE
        staple_prob = sitk.STAPLE([m1, m2], 1.0) # 1.0 = foreground value

        # Thresholding
        cons_bin = staple_prob > THRESH
        
        out_path = os.path.join(OUT_BIN_ROOT, rel)
        ensure_dir(os.path.dirname(out_path))
        sitk.WriteImage(sitk.Cast(cons_bin, sitk.sitkUInt8), out_path)
        
        print(f"Generated STAPLE consensus: {out_path}")