# XRay-Vision

AI-powered chest X-ray analysis application with multiple pre-trained models.

## Overview

XRay-Vision provides chest X-ray analysis using various deep learning models for classification and segmentation tasks.

## Structure

```
XRay-Vision/
├── app.py                  # Main application entry point
├── xray_vision.py          # Core image processing logic
├── model.py                # Model loading and base class
├── models/
│   ├── ported_kaggle_cnn/
│   │   ├── model.py
│   │   └── weights.pth
│   ├── chexnet/
│   │   ├── model.py
│   │   └── weights.pth
│   ├── efficientnet_b0/
│   │   ├── model.py
│   │   └── weights.pth
│   ├── resnet50/
│   │   ├── model.py
│   │   └── weights.pth
│   └── swin_unetr/
│       ├── model.py
│       └── weights.pth
├── dataset/                # Dataset handling and preprocessing
├── requirements.txt        # Python dependencies
└── README.md               # This file
```

## Models Supported

- **resnet50**: ResNet50 backbone for classification
- **chexnet**: CheXNet adapted for chest X-rays
- **efficientnet_b0**: EfficientNetB0 for classification
- **swin_unetr**: Swin-UNETR for segmentation
- **ported_kaggle_cnn**: Ported Kaggle CNN model

## Usage

```bash
python app.py --image path/to/xray.jpg --model resnet50 --output results/
```

## Dependencies

See `requirements.txt` for required packages.