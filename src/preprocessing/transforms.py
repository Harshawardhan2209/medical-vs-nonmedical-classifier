"""
Image preprocessing transforms for medical vs non-medical classification.

This module provides image transformation functions using torchvision.transforms
for consistent preprocessing of input images.
"""

import torchvision.transforms as transforms


def get_transforms(train: bool = True):
    """
    Get image preprocessing transforms.
    
    Args:
        train (bool): Whether to return training transforms or validation/test transforms.
                     Currently returns the same transforms for both cases.
    
    Returns:
        torchvision.transforms.Compose: Composed image transforms
    """
    # ImageNet normalization statistics
    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
    
    # Common transforms for both training and validation/test
    transform_list = [
        transforms.Resize(224),              # Resize shorter side to 224
        transforms.CenterCrop(224),          # Center crop to 224x224
        transforms.ToTensor(),               # Convert PIL Image to tensor [0,1]
        normalize                            # Normalize with ImageNet stats
    ]
    
    # Note: Additional augmentations for training could be added here
    # if train:
    #     transform_list.insert(0, transforms.RandomHorizontalFlip(p=0.5))
    #     transform_list.insert(1, transforms.RandomRotation(10))
    
    return transforms.Compose(transform_list)


# Convenience functions for specific use cases
def get_train_transforms():
    """Get transforms for training data."""
    return get_transforms(train=True)


def get_val_transforms():
    """Get transforms for validation/test data."""
    return get_transforms(train=False)
