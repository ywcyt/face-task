# MATLAB Face Recognition (Course Project)

This repository contains a MATLAB-based closed-set face recognition workflow built with HOG features and weighted kNN.

The public version includes source code only. Personal photos and generated model artifacts are intentionally excluded.

## What Is Included

- Training script: train_face_recognition.m
- Real-time recognition script: realtime_face_recognition.m
- Face alignment and normalization helpers:
  - face_peizun.m
  - batch_unify_face_labeled.m
  - unify_face_labeled_pixels.m
  - affinetransMatrix.m
  - applyAffineTransform.m

## Requirements

- MATLAB (recommended R2021a or newer)
- Computer Vision Toolbox
- Image Processing Toolbox
- Optional: MATLAB Support Package for USB Webcams (for webcam mode)

## Quick Start

1. Prepare your local dataset
- Put your own face images under the local dataset folder face_labeled/person_name/.
- Each person should have multiple images (the training script expects around 10 images/person by default).

2. (Optional) Normalize image size/pixels
- Run unify_face_labeled_pixels.m or batch_unify_face_labeled.m.

3. Train model
- Run train_face_recognition.m.
- The script evaluates closed-set accuracy and (locally) saves trainedFaceNet.mat.

4. Run recognition
- Run realtime_face_recognition.m.
- If webcam is unavailable, the script switches to image-folder fallback mode.

## Privacy And Public Release Notes

- Personal photo folders are ignored by Git via .gitignore.
- Common image file extensions are ignored globally in this repo.
- Generated model file trainedFaceNet.mat is ignored.

This setup helps keep the public repository source-only and avoids leaking personal data.

## Suggested Project Layout (Local)

- source code in repository root
- local datasets in ignored folders (for example: face_labeled, origin, face_final)
- generated model files kept local only

## Reproducibility Tips

- Keep class folder names stable between training and evaluation.
- Use consistent image capture conditions for better baseline performance.
- Adjust parameters in train_face_recognition.m, especially:
  - faceSize
  - trainPerPerson
  - kNeighbors
  - augmentRounds

## Disclaimer

This project is for educational use. Make sure your data collection and usage comply with local privacy regulations and your course policy.