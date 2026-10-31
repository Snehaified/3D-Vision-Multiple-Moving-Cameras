# 3D Vision for Multiple and Moving Cameras — Lab 2025/26

MATLAB implementation of a full 3D reconstruction pipeline from camera calibration to sparse 3D point cloud recovery.

## Pipeline Overview

### Section 1 — Camera Calibration (`Section_1/`)
Estimates the **intrinsic parameters** of a camera using:
- Checkerboard pattern calibration (Zhang's method via homography)
- Custom pattern calibration
- Outputs: intrinsic matrix `A`, saved to `section1_results.mat`

  <img width="976" height="662" alt="image" src="https://github.com/user-attachments/assets/5c6a1dcd-c082-442c-bd10-e91f6c31a117" />


Key scripts:
- `Chaudhary_Sneha_1.m` — main calibration script
- `homography_solve_vmmc.m`, `homography_refine_vmmc.m` — homography estimation and refinement
- `internal_parameters_solve_vmmc.m`, `external_parameters_solve_vmmc.m` — parameter extraction
- `get_user_points_vmmc.m`, `get_real_points_checkerboard_vmmc.m` — point selection utilities

### Section 2 — Feature Matching (`Chaudhary_Sneha_2.m`)
Finds **local correspondences** between multiple views of a scene:
- SIFT feature detection and matching (MATLAB Computer Vision Toolbox)
- Fundamental matrix estimation via RANSAC (`vgg_gui_F` from VGG-MVG toolbox)
- Outputs: matched point pairs and best view configuration, saved to `section2_results.mat`

### Section 3 — 3D Reconstruction (`Chaudhary_Sneha_3.m`)
Full **projective reconstruction** pipeline:
1. N-view consistent matching
2. Initial projective reconstruction from 2 cameras
3. Projective Bundle Adjustment (N cameras) using ACT-lite toolbox
4. Refined fundamental matrix from optimised projection matrices
5. Metric upgrade via Essential matrix + known intrinsics
6. Triangulation and sparse 3D point cloud
   
<img width="648" height="640" alt="image" src="https://github.com/user-attachments/assets/81935679-ed2c-4de2-9566-4c4e68fc3600" />

## Dependencies

| Toolbox | Purpose |
|---|---|
| MATLAB Computer Vision Toolbox | `detectSIFTFeatures`, `matchFeatures` |
| [VGG-MVG Toolbox](http://www.robots.ox.ac.uk/~vgg/hzbook/code/) | `vgg_gui_F`, multi-view geometry utilities |
| ACT-lite | Projective bundle adjustment |

Place `vgg-mvg/` and `LAVI (2)/ACT_lite/` in the project root before running.

## Data

- `Section_1/FixedCamera_Data/` — checkerboard calibration images
- `Section_1/CustomPattern_Data/` — custom pattern calibration images
- `SceneData2/`, `SceneData3/` — multi-view scene images for reconstruction
- `worked/`, `books/` — additional scene datasets

## Usage

Run sections in order:
```matlab
% 1. Camera calibration
cd Section_1
run('Chaudhary_Sneha_1.m')

% 2. Feature matching (from project root)
run('Chaudhary_Sneha_2.m')

% 3. 3D reconstruction
run('Chaudhary_Sneha_3.m')
```

Each section saves its outputs as `.mat` files loaded by the next stage.

## Course

3D Vision for Multiple and Moving Cameras (3DVMMC) — Lab Evaluation 2025/26
