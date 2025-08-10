# Dataset Builder Usage Guide

## Overview
The `build_dataset.py` script creates a balanced medical vs non-medical image classification dataset with proper train/validation/test splits.

## Features
- **Data Acquisition**: Downloads multiple medical and non-medical datasets
- **Harmonization**: Converts all images to consistent format (224x224 RGB JPEG)
- **Balancing**: Creates balanced 2-class dataset (medical/non-medical)
- **Splitting**: Creates 70/15/15 train/validation/test splits
- **Manifest Export**: Generates CSV file with image paths and labels

## Usage

### Basic Usage
```bash
python src/utils/build_dataset.py
```

### Custom Configuration
```bash
python src/utils/build_dataset.py \
    --data-root /path/to/data \
    --target-size 10000 \
    --seed 42
```

### Parameters
- `--data-root`: Root directory for data storage (default: "data")
- `--target-size`: Target total number of images (default: 8000) 
- `--seed`: Random seed for reproducibility (default: 42)

## Output Structure
```
data/
├── raw/                    # Downloaded datasets
│   ├── mednist/
│   ├── nih_chestxray/
│   ├── covid19_radiography/
│   └── imagenet_mini/
├── processed/              # Harmonized images
│   ├── medical/
│   └── nonmedical/
├── final/                  # Split dataset
│   ├── train/
│   │   ├── medical/
│   │   └── nonmedical/
│   ├── val/
│   │   ├── medical/
│   │   └── nonmedical/
│   └── test/
│       ├── medical/
│       └── nonmedical/
└── dataset_manifest.csv    # CSV with paths and labels
```

## Dataset Sources

### Medical Datasets
1. **MedNIST** (via TorchIO): Multi-organ medical images
2. **NIH ChestX-ray**: Chest X-ray images (subset)
3. **COVID-19 Radiography**: COVID-19 chest X-rays (subset)

### Non-Medical Datasets  
1. **ImageNet-Mini**: Natural images (subset)
2. **COCO**: Common objects in context (optional)

## CSV Manifest Format
The generated CSV contains the following columns:
- `image_path`: Relative path from data root
- `absolute_path`: Full system path to image
- `class_name`: "medical" or "nonmedical" 
- `class_id`: 0 (medical) or 1 (nonmedical)
- `split`: "train", "val", or "test"

## Example CSV Output
```csv
image_path,absolute_path,class_name,class_id,split
train/medical/medical_000001.jpg,/full/path/data/final/train/medical/medical_000001.jpg,medical,0,train
train/nonmedical/nonmedical_000001.jpg,/full/path/data/final/train/nonmedical/nonmedical_000001.jpg,nonmedical,1,train
```

## Requirements
Ensure all dependencies are installed:
```bash
pip install -r requirements.txt
```

Key dependencies:
- torch, torchvision
- torchio (for MedNIST)
- requests (for downloads) 
- pillow (image processing)
- pandas (CSV export)
- tqdm (progress bars)

## Notes
- The script handles download failures gracefully by creating dummy data for demonstration
- Real dataset downloads may require:
  - Kaggle API credentials (for COVID-19 dataset)
  - ImageNet registration and agreement to terms
  - Significant download time and storage space
- All images are resized to 224x224 for consistency
- Random sampling ensures balanced class distribution
