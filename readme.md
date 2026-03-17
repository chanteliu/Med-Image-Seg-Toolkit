# Medical Image Segmentation and Analysis Toolkit

This project comprises a suite of Python scripts designed for the segmentation, analysis, and evaluation of medical images (such as breast tumor ultrasound/MRI scans, etc.). It covers a complete workflow ranging from traditional region-growing algorithms and cutting-edge large models (SAM 2), to automated analysis via Large Language Model code interpreters, and finally to expert annotation consensus (STAPLE).

## File Descriptions and Functional Modules

This project consists of the following four core modules:

### 1. `staple_consensus.py` (STAPLE Expert Consensus Algorithm)
Used to compute a consensus result from segmentation masks (in NIfTI format) independently delineated by two physicians (experts).
- **Functionality**: Implements the STAPLE (Simultaneous Truth and Performance Level Evaluation) algorithm using SimpleITK.
- **Features**: Automatically aligns the image geometric spaces of different experts (via Resampling) and generates a final binarized consensus mask based on a specified probability threshold (default: 0.5).

### 2. `api.py` (Longitudinal Tumor Analysis via GPT-5.1 Code Interpreter)
Leverages the OpenAI API and its cloud-based Code Interpreter to perform automated analysis on a patient's baseline and follow-up images.
- **Functionality**: Automatically parses physical dimension and coordinate information embedded in filenames, and executes adaptive ROI extraction and image segmentation.
- **Features**:
- Supports the conversion of pixel values ​​into physical dimensions (cm/mm). 
- Automatically evaluates tumor response (PR, PD, SD) in accordance with RECIST criteria. 
- Automatically downloads generated overlay images, segmentation masks, and comparison tables (CSV) from the OpenAI cloud sandbox environment.

### 3. `region_growing.py` (Traditional Region Growing Segmentation Algorithm)
A semi-automated image segmentation script based on traditional computer vision techniques and morphological operations.
- **Functionality**: Automatically extracts seed point coordinates (X, Y) from filenames and executes a Flood Fill algorithm.
- **Features**:
- Includes a complete preprocessing pipeline: CLAHE histogram equalization + Gaussian blur denoising. - Includes a robust post-processing pipeline: removal of small connected components, hole filling, morphological closing operations, and retention of the largest connected component.

### 4. `SAM2.py` (Zero-shot Image Segmentation based on SAM 2)
Leverages Meta's recently open-sourced Segment Anything Model 2 (SAM 2) for medical image segmentation.
- **Functionality**: Extracts coordinates embedded in filenames to serve as "Point Prompts," then invokes the SAM 2 model to generate high-precision segmentation masks.
- **Features**: Automatically extracts the largest connected component, filters out noise, and simultaneously saves both the binarized mask and an overlay image featuring red contour lines.

## Environment Dependencies

Running the various scripts within this project requires different libraries. Python 3.8+ is recommended.

```bash
# Basic Image Processing & STAPLE
pip install numpy SimpleITK opencv-python scikit-image pandas tqdm

# OpenAI API Analysis
pip install openai requests

# SAM 2 Related (Please refer to the official tutorial for SAM 2 installation)
pip install torch hydra-core