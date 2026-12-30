# 3D Geometry-Based Computer Vision Pipeline for Heavy Vehicle Classification

## 📌 Overview
A monocular camera detects vehicles in image coordinates, but their apparent size also depends on distance, pose and camera calibration. Physical dimensions cannot be inferred reliably from a bounding box alone.

This research project investigates whether a calibrated, fixed-camera computer vision pipeline can estimate the physical width and height of vehicle rear faces and support dimension-based vehicle classification (vans, buses, trucks and semi-trailers). It combines deep learning segmentation with classical projective geometry, without requiring LiDAR or stereo cameras.

### 📸 Visual Demo
![Vehicle detection, tracking and segmentation demo](demo.gif)

The demo illustrates the pipeline's behavior; it is not an independent measurement-accuracy or classification-accuracy evaluation.

> **Note:** This repository is a sanitized version of my Master's Thesis project, completed in collaboration with South Engineering srl and the University of Naples Federico II. Proprietary video data and custom-trained weights have been excluded.

## 🏗️ Architecture Pipeline
1. **Detection & Tracking:** YOLO11s and multi-object tracking associate vehicle observations over time.
2. **Segmentation:** SAM2 (Segment Anything Model 2) estimates vehicle silhouettes.
3. **Geometric Measurement:** Road-plane homography and calibrated monocular projection are used to estimate physical width and height.

## 📊 Key Results

### Physical dimension estimation (offline feasibility study)

The final analysis includes all **60 passenger vehicles**. Mean absolute error (MAE) was measured against vehicle reference dimensions.

| Method | Width MAE | Height MAE |
| --- | ---: | ---: |
| Monocular geometry pipeline | 0.152 m | 0.143 m |
| Constant-mean reference (in-sample) | 0.0795 m | 0.0739 m |

The constant-mean reference computed on the same sample had lower error for both dimensions. Six of 60 measurements (10%) had summed absolute width and height errors above 0.50 m.

These results indicate the limitations of the evaluated approach. They do not establish metric accuracy on unseen vehicles or cameras. The reference is descriptive and in-sample, not an independently validated predictive baseline.

### Heavy-vehicle segmentation (exploratory)
In separate exploratory comparisons, SAM2 with per-transit propagation retained semi-trailer classification coverage that was lost with the custom-trained YOLO segmentation model in the tested footage. This observation is not an independently validated classification-accuracy result.

The [portfolio research summary](https://github.com/aminfatemihaghighi/amin-portfolio/blob/main/public/summaries/research-summary-en.txt) provides further context and distinguishes the physical-dimension experiment from the separate preliminary image-space reprojection study.

## 🚀 Quick Start

### Prerequisites
*   Python 3.10+
*   PyTorch (CPU or CUDA)
*   Ultralytics (YOLO)
*   SAM2 (Meta)

### Installation
1. Clone the repository:
   ```bash
   git clone https://github.com/aminfatemihaghighi/heavy-vehicle-geometry-cv.git
   cd heavy-vehicle-geometry-cv
   ```

## Related engineering projects

[Explore all eight projects and their evidence, case studies and credited repositories](PROJECTS.md).
