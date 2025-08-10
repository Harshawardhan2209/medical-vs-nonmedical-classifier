"""
Pipeline module for medical vs non-medical image classification.

This module provides a unified API for inference on trained models.
"""

from .infer import ImageClassifier, create_classifier, EfficientNetClassifier

__all__ = ['ImageClassifier', 'create_classifier', 'EfficientNetClassifier']
