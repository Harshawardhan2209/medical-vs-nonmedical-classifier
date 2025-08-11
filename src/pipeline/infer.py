"""
Unified preprocessing and inference API for medical vs non-medical image classification.

This module provides a simple, high-level interface for running inference on images
using trained models. It handles model loading, preprocessing, batching, and label mapping.
"""

import os
import warnings
from pathlib import Path
from typing import List, Union, Optional, Dict, Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import models
import torchvision.transforms as transforms
from PIL import Image
import numpy as np

# Import preprocessing transforms
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from preprocessing.transforms import get_val_transforms


class EfficientNetClassifier(nn.Module):
    """EfficientNet-B0 based classifier for binary classification."""
    
    def __init__(self, num_classes: int = 2, pretrained: bool = True):
        """
        Initialize EfficientNet-B0 classifier.
        
        Args:
            num_classes (int): Number of output classes (default: 2)
            pretrained (bool): Whether to use pretrained weights (default: True)
        """
        super(EfficientNetClassifier, self).__init__()
        
        # Load pretrained EfficientNet-B0
        self.backbone = models.efficientnet_b0(pretrained=pretrained)
        
        # Replace classifier head with custom linear layer for binary classification
        # EfficientNet-B0 has 1280 features in the classifier
        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=0.2, inplace=True),
            nn.Linear(in_features, num_classes)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the network."""
        return self.backbone(x)


class ImageListDataset(Dataset):
    """Dataset for loading images from a list of paths."""
    
    def __init__(self, image_paths: List[Union[str, Path]], transform=None):
        """
        Initialize dataset.
        
        Args:
            image_paths (List[Union[str, Path]]): List of image file paths
            transform: Optional transform to apply to images
        """
        self.image_paths = [Path(p) for p in image_paths]
        self.transform = transform
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        image_path = self.image_paths[idx]
        
        try:
            # Load image
            image = Image.open(image_path).convert('RGB')
            
            # Apply transforms
            if self.transform:
                image = self.transform(image)
            
            return image, str(image_path)
        except Exception as e:
            # Log warning and return a dummy image
            warnings.warn(f"Failed to load image {image_path}: {e}")
            # Create a dummy RGB image
            dummy_image = Image.new('RGB', (224, 224), color='black')
            if self.transform:
                dummy_image = self.transform(dummy_image)
            return dummy_image, str(image_path)


class ImageClassifier:
    """
    Unified inference API for image classification.
    
    Provides a simple interface for loading models and running inference on images.
    Handles preprocessing, batching, device management, and label mapping.
    
    Example:
        >>> clf = ImageClassifier(model_path="best_model.pth", device="cuda")
        >>> labels = clf.predict(["img1.jpg", "img2.jpg"], batch_size=32)
    """
    
    def __init__(
        self,
        model_path: Union[str, Path],
        device: Optional[Union[str, torch.device]] = None,
        class_names: Optional[List[str]] = None,
        num_classes: int = 2,
        confidence_threshold: float = 0.5
    ):
        """
        Initialize the ImageClassifier.
        
        Args:
            model_path (Union[str, Path]): Path to the trained model checkpoint
            device (Optional[Union[str, torch.device]]): Device to run inference on.
                If None or "auto", automatically selects CUDA if available, else CPU.
                Other options: "cuda", "cpu", or a torch.device object.
            class_names (Optional[List[str]]): List of class names. If None, uses
                ['nonmedical', 'medical'] for binary classification.
            num_classes (int): Number of classes in the model (default: 2)
            confidence_threshold (float): Confidence threshold for predictions (default: 0.5)
        """
        self.model_path = Path(model_path)
        self.num_classes = num_classes
        self.confidence_threshold = confidence_threshold
        
        # Set up device
        if device is None or device == "auto":
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        elif isinstance(device, str):
            self.device = torch.device(device)
        else:
            self.device = device
        
        # Set up class names
        if class_names is None:
            self.class_names = ['nonmedical', 'medical']  # Default for binary classification
        else:
            self.class_names = class_names
        
        if len(self.class_names) != num_classes:
            raise ValueError(f"Number of class names ({len(self.class_names)}) must match num_classes ({num_classes})")
        
        # Set up preprocessing transforms
        self.transform = get_val_transforms()
        
        # Load model
        self.model = self._load_model()
        self.model.eval()
        
        print(f"ImageClassifier initialized on device: {self.device}")
        print(f"Model loaded from: {self.model_path}")
        print(f"Classes: {self.class_names}")
    
    def _load_model(self) -> nn.Module:
        """
        Load the trained model from checkpoint.
        
        Returns:
            nn.Module: Loaded model
        """
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model file not found: {self.model_path}")
        
        # Initialize model architecture
        model = EfficientNetClassifier(num_classes=self.num_classes, pretrained=False)
        
        # Load checkpoint
        checkpoint = torch.load(self.model_path, map_location=self.device, weights_only=True)
        
        # Handle different checkpoint formats
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
        
        model = model.to(self.device)
        return model
    
    def predict(
        self,
        image_paths: Union[str, Path, List[Union[str, Path]]],
        batch_size: int = 32,
        return_probabilities: bool = False,
        return_confidence: bool = False
    ) -> Union[List[str], Dict[str, Any]]:
        """
        Predict labels for a list of images.
        
        Args:
            image_paths (Union[str, Path, List[Union[str, Path]]]): Single image path or list of image paths
            batch_size (int): Batch size for inference (default: 32)
            return_probabilities (bool): Whether to return class probabilities (default: False)
            return_confidence (bool): Whether to return confidence scores (default: False)
        
        Returns:
            Union[List[str], Dict[str, Any]]: 
                If return_probabilities and return_confidence are False: List of predicted class names
                Otherwise: Dictionary with 'labels', and optionally 'probabilities' and 'confidences'
        """
        # Handle single image case
        if isinstance(image_paths, (str, Path)):
            image_paths = [image_paths]
        
        # Validate image paths
        valid_paths = []
        for path in image_paths:
            path = Path(path)
            if path.exists():
                valid_paths.append(path)
            else:
                warnings.warn(f"Image file not found: {path}")
        
        if not valid_paths:
            raise ValueError("No valid image paths provided")
        
        # Create dataset and dataloader
        dataset = ImageListDataset(valid_paths, transform=self.transform)
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,  # Set to 0 to avoid multiprocessing issues on Windows
            pin_memory=True if self.device.type == 'cuda' else False
        )
        
        # Run inference
        all_predictions = []
        all_probabilities = []
        all_confidences = []
        all_paths = []
        
        self.model.eval()
        with torch.no_grad():
            for batch_images, batch_paths in dataloader:
                batch_images = batch_images.to(self.device)
                
                # Forward pass
                outputs = self.model(batch_images)
                
                # Apply softmax to get probabilities
                probabilities = F.softmax(outputs, dim=1)
                
                # Get predictions and confidences
                confidences, predicted_indices = torch.max(probabilities, 1)
                
                # Convert to numpy for easier handling
                probabilities_np = probabilities.cpu().numpy()
                predicted_indices_np = predicted_indices.cpu().numpy()
                confidences_np = confidences.cpu().numpy()
                
                # Store results
                all_probabilities.extend(probabilities_np.tolist())
                all_confidences.extend(confidences_np.tolist())
                all_predictions.extend([self.class_names[idx] for idx in predicted_indices_np])
                all_paths.extend(batch_paths)
        
        # Prepare return value
        if not return_probabilities and not return_confidence:
            return all_predictions
        
        result = {'labels': all_predictions, 'paths': all_paths}
        
        if return_probabilities:
            result['probabilities'] = all_probabilities
        
        if return_confidence:
            result['confidences'] = all_confidences
        
        return result
    
    def predict_single(
        self,
        image_path: Union[str, Path],
        return_probabilities: bool = False,
        return_confidence: bool = False
    ) -> Union[str, Dict[str, Any]]:
        """
        Predict label for a single image.
        
        Args:
            image_path (Union[str, Path]): Path to the image
            return_probabilities (bool): Whether to return class probabilities (default: False)
            return_confidence (bool): Whether to return confidence score (default: False)
        
        Returns:
            Union[str, Dict[str, Any]]: 
                If return_probabilities and return_confidence are False: Predicted class name
                Otherwise: Dictionary with prediction details
        """
        result = self.predict(
            [image_path],
            batch_size=1,
            return_probabilities=return_probabilities,
            return_confidence=return_confidence
        )
        
        if isinstance(result, list):
            return result[0]
        else:
            # Extract single item from each list in the result
            single_result = {
                'label': result['labels'][0],
                'path': result['paths'][0]
            }
            if 'probabilities' in result:
                single_result['probabilities'] = result['probabilities'][0]
            if 'confidences' in result:
                single_result['confidence'] = result['confidences'][0]
            return single_result
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about the loaded model.
        
        Returns:
            Dict[str, Any]: Dictionary with model information
        """
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        
        return {
            'model_path': str(self.model_path),
            'device': str(self.device),
            'num_classes': self.num_classes,
            'class_names': self.class_names,
            'total_parameters': total_params,
            'trainable_parameters': trainable_params,
            'confidence_threshold': self.confidence_threshold
        }
    
    def __repr__(self):
        return (f"ImageClassifier(model_path='{self.model_path}', "
                f"device='{self.device}', classes={self.class_names})")


def create_classifier(
    model_path: Union[str, Path],
    device: str = "auto",
    **kwargs
) -> ImageClassifier:
    """
    Convenience function to create an ImageClassifier instance.
    
    Args:
        model_path (Union[str, Path]): Path to the trained model checkpoint
        device (str): Device to use ('auto', 'cuda', 'cpu')
        **kwargs: Additional arguments passed to ImageClassifier
    
    Returns:
        ImageClassifier: Initialized classifier instance
    """
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    
    return ImageClassifier(model_path=model_path, device=device, **kwargs)
