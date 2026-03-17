import sys
import subprocess
import os
import json
import base64
from pathlib import Path

# ============================
# 0. Install dependencies (required for the first run, can be kept)
# ============================
subprocess.run([sys.executable, "-m", "pip", "install", "--upgrade", "openai", "requests"], check=False)

import requests
from openai import OpenAI

# ============================
# 1. Basic Configuration
# ============================
# Retrieve the API key uniformly from environment variables
API_KEY = os.environ["OPENAI_API_KEY"]

MODEL_NAME = "gpt-5.1"
# Initialize the client. It automatically uses the key from the environment.
client = OpenAI(api_key=API_KEY)

# Base directory containing all patient subfolders
BASE_DIR = r"C:\Users\Admin\Desktop\机构2 第二次"

# ============================
# 2. Utility Functions
# ============================
def parse_filename_for_metadata(fname: str):
    """Parse spatial metadata and physical dimensions from the structured filename."""
    stem = Path(fname).stem
    parts = stem.split()
    if len(parts) != 5:
        raise ValueError(f"Filename {fname} not in expected 'Series Width Height CX CY.png' format")
    series = int(parts[0])
    width_cm = float(parts[1])
    height_cm = float(parts[2])
    cx = int(parts[3])
    cy = int(parts[4])
    return {
        "original_filename": fname,
        "series": series,
        "width_cm": width_cm,
        "height_cm": height_cm,
        "cx": cx,
        "cy": cy,
    }

def encode_image_as_data_url(path: str) -> str:
    """Encode local image to base64 data URL for API transmission."""
    suffix = Path(path).suffix.lower()
    if suffix in [".jpg", ".jpeg"]:
        mime = "image/jpeg"
    elif suffix == ".png":
        mime = "image/png"
    else:
        mime = "image/jpeg"

    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("utf-8")
    return f"data:{mime};base64,{b64}"

# ============================
# 3. Prompt Template
# ============================
PROMPT_TEMPLATE = """
Please analyze the attached images.

*** CRITICAL METADATA MAPPING ***
The file system may rename uploaded files. You MUST use the following mapping to retrieve metadata:
{mapping_str}

*** STEP 1: FILENAME PARSING (STRICT) ***
The filenames are in the format: `Series Width Height CX CY.png` (Space separated).
Example: `1 34.4 34 241 517.png` means Series=1, Width=34.4, Height=34, CX=241, CY=517.
Action: Use Python to match this regex: `^(\\d+)\\s+([\\d\\.]+)\\s+([\\d\\.]+)\\s+(\\d+)\\s+(\\d+)\\.png$`

*** STEP 2: EXECUTE THIS ALGORITHM EXACTLY ***

Output Requirements:
1. Overlay image: for each input image, save ONE overlay file in /mnt/data with the name:
   - overlay_seriesN.png
   where N is the integer "series" value from the metadata (for example, series=1 → overlay_series1.png).
   - Red: target segmentation contour
   - Yellow: final ROI bounding rectangle
2. Mask export: for each input image, save ONE binary mask file in /mnt/data with the name:
   - mask_seriesN.png   (0 = background, 1 = target)
   - Note: The mask must be strictly solid (no internal holes).
3. Sequential comparison table (CSV):
   - Save a single CSV file summarizing measurements across all images.
   - Use a simple name like sequential_comparison.csv.

Processing Steps:

1. Reading and preprocessing:
   - Read images in grayscale (8-bit).

2. Pixel–physical scale conversion:
   - px_per_cm_x = W / width_cm, px_per_cm_y = H / height_cm
   - cm_per_px_x = 1 / px_per_cm_x, cm_per_px_y = 1 / px_per_cm_y

3. Adaptive ROI Segmentation:
   - ROI is a square; side length s from 3 cm up to 20 cm, step 1 cm.
   - For each candidate ROI size:
     a. Crop the ROI centered at (cx, cy) (handle boundaries).
     b. Stats: Exclude the lowest 1% pixels; compute mean (μ) and standard deviation (σ).
     c. Thresholding: T = μ + K·σ, with K = 1.
     d. Denoising:
        - Apply a 3×3 median filter.
        - Apply one 3×3 elliptical-kernel opening followed by one closing.
     e. Connected-component filtering (on the denoised binary mask):
        - Discard very thin regions: aspect ratio < 0.2.
        - Discard too small regions: physical area < 0.3 cm² (area = pixel_count * cm_per_px_x * cm_per_px_y).
     f. Target selection:
        - If (cx, cy) falls within a component, choose that component.
        - Otherwise, choose the largest-area component (if any).
        - If no component is available, this ROI size is invalid → continue to the next larger ROI.
     g. Edge-touching check (on the selected component mask):
        - If the selected component touches the ROI boundary (top/bottom/left/right), deem this ROI invalid and continue the loop.
     h. Strict Mask Filling (Contour Reconstruction):
        - Take the binary mask of the selected component within the ROI.
        - Use `cv2.findContours` with mode `cv2.RETR_EXTERNAL` to retrieve ONLY the outermost contour (ignoring all internal holes).
        - Create a new blank (black) mask of the same size.
        - Use `cv2.drawContours` with `thickness=cv2.FILLED` (or -1) to draw this outer contour onto the new mask.
        - This reconstructed mask (strictly solid) is the FINAL target mask for this ROI size.
     i. Stop condition:
        - As soon as a valid ROI is found (non-empty, non-edge-touching, with a finalized solid target mask), STOP searching and fix that ROI and the corresponding mask.
   - If no valid ROI is found up to 20 cm, adopt the 20 cm result (if any component exists after filtering and filling).

4. Long diameter (Long) and contour overlay:
   - Take the convex hull of the FINAL, solid target mask from Step 3.
   - Compute maximum pairwise Euclidean distance on physical scale (mm).
   - Visualization: Draw target contour in red (2 px), ROI bounding rectangle in yellow (2 px).

5. Response Grading Logic (RECIST-style):
   - PR: If Delta_Long_Pct <= -30.
   - PD: If Delta_Long_Pct >= +20 AND Delta_Long_mm >= 5.0.
   - SD: Neither PR, nor PD.

VERY IMPORTANT:
- After saving each output file in /mnt/data, you MUST also expose it to the user by adding markdown links in your final message, using sandbox:/mnt/data/... URLs. For example, if the baseline image has series=1 and the follow-up image has series=2, you might output:
  - [Overlay - series 1](sandbox:/mnt/data/overlay_series1.png)
  - [Mask - series 1](sandbox:/mnt/data/mask_series1.png)
  - [Overlay - series 2](sandbox:/mnt/data/overlay_series2.png)
  - [Mask - series 2](sandbox:/mnt/data/mask_series2.png)
  - [Sequential CSV](sandbox:/mnt/data/sequential_comparison.csv)
- Make sure the filenames you use in the markdown links exactly match the filenames you used when saving the files in /mnt/data.
"""

# ============================
# 4. Single Patient Processing Engine
# ============================
def process_one_patient(patient_dir: Path):
    """Process longitudinal images for a single patient."""
    print(f"\n===== Processing patient: {patient_dir.name} =====")

    # Find all .png files in the patient directory 
    pngs = [p for p in patient_dir.glob("*.png")]
    
    # Filter files starting with "1 " (baseline) or "2 " (follow-up)
    pngs_filtered = [p for p in pngs if p.name.startswith("1 ") or p.name.startswith("2 ")]
    
    # Ensure there are at least 2 longitudinal images for RECIST comparison
    if len(pngs_filtered) < 2:
        print(f"  [WARN] Found {len(pngs_filtered)} pngs with prefix '1 ' or '2 ' in {patient_dir}, skipping.")
        return

    # Sort alphabetically to guarantee baseline comes before follow-up
    pngs_filtered = sorted(pngs_filtered, key=lambda x: x.name)
    image_paths = [str(p) for p in pngs_filtered[:2]]
    print("  Target image paths:", image_paths)

    # Construct metadata mapping for the LLM prompt
    metadata_list = [parse_filename_for_metadata(Path(p).name) for p in image_paths]
    mapping_str = json.dumps(metadata_list, ensure_ascii=False, indent=2)

    instructions = PROMPT_TEMPLATE.format(mapping_str=mapping_str)

    # Prepare image contents for API payload
    image_contents = []
    for p in image_paths:
        data_url = encode_image_as_data_url(p)
        image_contents.append({
            "type": "input_image",
            "image_url": data_url,
        })

    container = client.containers.create(
        name=f"breast-tumor-segmentation-{patient_dir.name}",
        memory_limit="4g",
    )
    print("  Container ID:", container.id)

    # Invoke the LLM code interpreter agent (temperature=0.0 enforces determinism)
    response = client.responses.create(
        model=MODEL_NAME,
        temperature=0.0,
        tools=[
            {
                "type": "code_interpreter",
                "container": container.id,
            }
        ],
        tool_choice="required",
        instructions=instructions,
        input=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": "Here are the images to process according to the above instructions.",
                    },
                    *image_contents,
                ],
            }
        ],
    )

    # Handle text output or response object
    try:
        print("  Model text output:")
        print(response.output_text)
    except AttributeError:
        print("  Model response object:", response)

    # Parse citations to extract generated files within the sandbox
    resp_dict = response.to_dict()
    files_to_download = {}  # Format: {(container_id, file_id): filename}

    for out_item in resp_dict.get("output", []):
        if out_item.get("type") != "message":
            continue
        for content in out_item.get("content", []):
            annotations = content.get("annotations") or []
            for ann in annotations:
                if ann.get("type") == "container_file_citation":
                    cid = ann["container_id"]
                    fid = ann["file_id"]
                    fname = ann.get("filename", "output.bin")
                    files_to_download[(cid, fid)] = fname  

    print("  Files extracted from container_file_citation:")
    for (cid, fid), fname in files_to_download.items():
        print(f"    container: {cid}, file: {fid}, name: {fname}")

    def download_container_file(container_id: str, file_id: str, local_filename: str):
        """Download output files from the cloud container to local directory."""
        url = f"https://api.openai.com/v1/containers/{container_id}/files/{file_id}/content"
        headers = {"Authorization": f"Bearer {API_KEY}"}
        r = requests.get(url, headers=headers, timeout=300)
        r.raise_for_status()
        out_path = patient_dir / local_filename
        with open(out_path, "wb") as f:
            f.write(r.content)
        print("  Successfully saved:", out_path)

    print("  Downloading generated files...")
    for (cid, fid), fname in files_to_download.items():
        # Filter specifically for required outputs (CSV, PNG overlays, and masks)
        if not (fname.endswith(".csv") or "overlay_series" in fname or "mask_series" in fname):
            continue
        download_container_file(cid, fid, fname)

    print(f"===== Processing completed for patient: {patient_dir.name} =====\n")

# ============================
# 5. Batch Processing Execution Pipeline
# ============================
base_path = Path(BASE_DIR)
# Iterate through all subdirectories (each represents one patient cohort)
patient_dirs = [p for p in base_path.iterdir() if p.is_dir()]

print("Found patient folders:", [p.name for p in patient_dirs])

for patient_dir in patient_dirs:
    process_one_patient(patient_dir)

print("All patients processed successfully.")