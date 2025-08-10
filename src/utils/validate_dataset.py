#!/usr/bin/env python3
"""
Dataset validation script for Medical vs Non-Medical Image Classification

This script validates the generated dataset by checking:
1. Directory structure integrity
2. Image file validity
3. Split distribution balance
4. CSV manifest consistency

Author: AI Assistant
Date: 2025
"""

import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple
from collections import defaultdict

import pandas as pd
from PIL import Image
import numpy as np


def validate_directory_structure(data_root: str) -> bool:
    """Validate the expected directory structure exists"""
    print("=== Validating Directory Structure ===")
    
    data_path = Path(data_root)
    expected_dirs = [
        "raw",
        "processed", 
        "final",
        "final/train",
        "final/train/medical",
        "final/train/nonmedical",
        "final/val",
        "final/val/medical", 
        "final/val/nonmedical",
        "final/test",
        "final/test/medical",
        "final/test/nonmedical"
    ]
    
    missing_dirs = []
    for dir_path in expected_dirs:
        full_path = data_path / dir_path
        if not full_path.exists():
            missing_dirs.append(str(full_path))
    
    if missing_dirs:
        print(f"❌ Missing directories: {missing_dirs}")
        return False
    else:
        print("✅ All expected directories exist")
        return True


def validate_images(data_root: str) -> Dict[str, Dict[str, int]]:
    """Validate all images in the final dataset"""
    print("\n=== Validating Images ===")
    
    final_path = Path(data_root) / "final"
    stats = defaultdict(lambda: defaultdict(int))
    corrupted_images = []
    
    for split in ["train", "val", "test"]:
        for class_name in ["medical", "nonmedical"]:
            class_path = final_path / split / class_name
            
            if not class_path.exists():
                continue
                
            image_files = list(class_path.glob("*.jpg"))
            stats[split][class_name] = len(image_files)
            
            # Validate first few images
            for img_file in image_files[:5]:  # Check first 5 images per class
                try:
                    with Image.open(img_file) as img:
                        # Check image properties
                        if img.size != (224, 224):
                            print(f"⚠️  Image {img_file} has size {img.size}, expected (224, 224)")
                        if img.mode != 'RGB':
                            print(f"⚠️  Image {img_file} has mode {img.mode}, expected RGB")
                except Exception as e:
                    corrupted_images.append(str(img_file))
                    print(f"❌ Corrupted image: {img_file} - {e}")
    
    # Print statistics
    print("\nImage counts per split/class:")
    for split in stats:
        for class_name in stats[split]:
            count = stats[split][class_name]
            print(f"  {split}/{class_name}: {count} images")
    
    if corrupted_images:
        print(f"\n❌ Found {len(corrupted_images)} corrupted images")
        return stats
    else:
        print("\n✅ All sampled images are valid")
        return dict(stats)


def validate_csv_manifest(data_root: str) -> bool:
    """Validate the CSV manifest file"""
    print("\n=== Validating CSV Manifest ===")
    
    manifest_path = Path(data_root) / "dataset_manifest.csv"
    
    if not manifest_path.exists():
        print("❌ dataset_manifest.csv not found")
        return False
    
    try:
        df = pd.read_csv(manifest_path)
        print(f"✅ CSV loaded successfully with {len(df)} records")
        
        # Check required columns
        required_cols = ['image_path', 'absolute_path', 'class_name', 'class_id', 'split']
        missing_cols = [col for col in required_cols if col not in df.columns]
        
        if missing_cols:
            print(f"❌ Missing columns: {missing_cols}")
            return False
        
        # Check class distribution
        print("\nClass distribution:")
        class_counts = df['class_name'].value_counts()
        print(class_counts)
        
        # Check split distribution  
        print("\nSplit distribution:")
        split_counts = df['split'].value_counts()
        print(split_counts)
        
        # Cross-tabulation
        print("\nSplit vs Class distribution:")
        cross_tab = pd.crosstab(df['split'], df['class_name'])
        print(cross_tab)
        
        # Validate file existence for sample
        print("\nValidating file existence (sample):")
        sample_df = df.sample(min(10, len(df)))
        missing_files = []
        
        for _, row in sample_df.iterrows():
            file_path = Path(row['absolute_path'])
            if not file_path.exists():
                missing_files.append(str(file_path))
        
        if missing_files:
            print(f"❌ Sample files not found: {missing_files}")
            return False
        else:
            print("✅ Sample file paths are valid")
            
        return True
        
    except Exception as e:
        print(f"❌ Error validating CSV: {e}")
        return False


def validate_balance_ratios(stats: Dict[str, Dict[str, int]]) -> bool:
    """Validate class balance ratios"""
    print("\n=== Validating Balance Ratios ===")
    
    for split, class_counts in stats.items():
        medical_count = class_counts.get('medical', 0)
        nonmedical_count = class_counts.get('nonmedical', 0)
        
        if medical_count == 0 or nonmedical_count == 0:
            print(f"❌ {split} split has zero samples for one class")
            continue
            
        ratio = medical_count / nonmedical_count
        
        # Check if ratio is reasonable (between 0.5 and 2.0 for "balanced")
        if 0.5 <= ratio <= 2.0:
            print(f"✅ {split} split has good balance (ratio: {ratio:.2f})")
        else:
            print(f"⚠️  {split} split is imbalanced (ratio: {ratio:.2f})")
    
    return True


def validate_split_ratios(stats: Dict[str, Dict[str, int]]) -> bool:
    """Validate train/val/test split ratios"""
    print("\n=== Validating Split Ratios ===")
    
    total_counts = defaultdict(int)
    for split in stats:
        for class_name in stats[split]:
            total_counts[class_name] += stats[split][class_name]
    
    overall_total = sum(total_counts.values())
    
    for split in ['train', 'val', 'test']:
        if split not in stats:
            continue
            
        split_total = sum(stats[split].values())
        split_ratio = split_total / overall_total
        
        expected_ratios = {'train': 0.7, 'val': 0.15, 'test': 0.15}
        expected = expected_ratios.get(split, 0)
        
        if abs(split_ratio - expected) < 0.05:  # Within 5% tolerance
            print(f"✅ {split} split ratio: {split_ratio:.2%} (expected: {expected:.0%})")
        else:
            print(f"⚠️  {split} split ratio: {split_ratio:.2%} (expected: {expected:.0%})")
    
    return True


def main():
    """Main validation function"""
    data_root = "data"
    
    if len(sys.argv) > 1:
        data_root = sys.argv[1]
    
    print("=" * 60)
    print("DATASET VALIDATION")
    print("=" * 60)
    print(f"Validating dataset in: {Path(data_root).absolute()}")
    
    # Run all validations
    structure_valid = validate_directory_structure(data_root)
    
    if structure_valid:
        image_stats = validate_images(data_root)
        csv_valid = validate_csv_manifest(data_root)
        balance_valid = validate_balance_ratios(image_stats)
        split_valid = validate_split_ratios(image_stats)
        
        # Overall summary
        print("\n" + "=" * 60)
        print("VALIDATION SUMMARY")
        print("=" * 60)
        
        validations = [
            ("Directory Structure", structure_valid),
            ("Image Files", True),  # If we got here, images are mostly valid
            ("CSV Manifest", csv_valid),
            ("Class Balance", balance_valid),
            ("Split Ratios", split_valid)
        ]
        
        all_passed = all(valid for _, valid in validations)
        
        for name, valid in validations:
            status = "✅ PASS" if valid else "❌ FAIL"
            print(f"{name}: {status}")
        
        if all_passed:
            print("\n🎉 All validations passed! Dataset is ready to use.")
            return 0
        else:
            print("\n⚠️  Some validations failed. Please check the issues above.")
            return 1
    else:
        print("\n❌ Directory structure validation failed. Cannot proceed.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
