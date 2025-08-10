# ImageClassifier Pipeline API

This module provides a unified preprocessing and inference API for medical vs non-medical image classification. It offers a simple, high-level interface for running inference on trained models with automatic preprocessing, batching, and device management.

## Key Features

- **Unified Interface**: Simple API that handles model loading, preprocessing, and inference
- **Batch Processing**: Efficient batch processing with configurable batch sizes
- **Device Management**: Automatic GPU/CPU device selection with manual override options
- **Preprocessing Pipeline**: Uses consistent validation transforms from the training pipeline
- **Error Handling**: Robust error handling for missing files and invalid inputs
- **Flexible Output**: Support for simple labels, probabilities, and confidence scores

## Quick Start

```python
from src.pipeline.infer import ImageClassifier

# Initialize classifier
clf = ImageClassifier(model_path="checkpoints/best_model.pth", device="cuda")

# Run inference on multiple images
image_paths = ["img1.jpg", "img2.jpg", "img3.jpg"]
labels = clf.predict(image_paths, batch_size=32)
print(labels)  # ['medical', 'nonmedical', 'medical']
```

## API Reference

### ImageClassifier

Main class for image classification inference.

#### Initialization

```python
clf = ImageClassifier(
    model_path="path/to/model.pth",     # Path to trained model checkpoint
    device="cuda",                      # Device to use ("cuda", "cpu", or None for auto)
    class_names=["nonmedical", "medical"], # Custom class names (optional)
    num_classes=2,                      # Number of classes (default: 2)
    confidence_threshold=0.5            # Confidence threshold (default: 0.5)
)
```

#### Methods

##### `predict(image_paths, batch_size=32, return_probabilities=False, return_confidence=False)`

Predict labels for multiple images.

**Parameters:**
- `image_paths`: Single image path or list of image paths
- `batch_size`: Batch size for processing (default: 32)
- `return_probabilities`: Whether to return class probabilities (default: False)
- `return_confidence`: Whether to return confidence scores (default: False)

**Returns:**
- If `return_probabilities` and `return_confidence` are False: List of predicted labels
- Otherwise: Dictionary with 'labels', 'paths', and optionally 'probabilities' and 'confidences'

**Examples:**

```python
# Simple prediction
labels = clf.predict(["img1.jpg", "img2.jpg"])
# Output: ['medical', 'nonmedical']

# Detailed prediction with probabilities and confidence
result = clf.predict(
    ["img1.jpg", "img2.jpg"], 
    return_probabilities=True, 
    return_confidence=True
)
# Output: {
#     'labels': ['medical', 'nonmedical'],
#     'paths': ['img1.jpg', 'img2.jpg'],
#     'probabilities': [[0.2, 0.8], [0.9, 0.1]],
#     'confidences': [0.8, 0.9]
# }
```

##### `predict_single(image_path, return_probabilities=False, return_confidence=False)`

Predict label for a single image.

**Parameters:**
- `image_path`: Path to the image
- `return_probabilities`: Whether to return class probabilities
- `return_confidence`: Whether to return confidence score

**Returns:**
- If `return_probabilities` and `return_confidence` are False: Predicted label string
- Otherwise: Dictionary with prediction details

**Example:**

```python
# Simple single prediction
label = clf.predict_single("image.jpg")
# Output: 'medical'

# Detailed single prediction
result = clf.predict_single(
    "image.jpg", 
    return_probabilities=True, 
    return_confidence=True
)
# Output: {
#     'label': 'medical',
#     'path': 'image.jpg',
#     'probabilities': [0.2, 0.8],
#     'confidence': 0.8
# }
```

##### `get_model_info()`

Get information about the loaded model.

**Returns:**
Dictionary with model information including device, classes, and parameter counts.

**Example:**

```python
info = clf.get_model_info()
print(info)
# Output: {
#     'model_path': 'checkpoints/best_model.pth',
#     'device': 'cuda:0',
#     'num_classes': 2,
#     'class_names': ['nonmedical', 'medical'],
#     'total_parameters': 4010110,
#     'trainable_parameters': 4010110,
#     'confidence_threshold': 0.5
# }
```

### Convenience Function

#### `create_classifier(model_path, device="auto", **kwargs)`

Convenience function to create an ImageClassifier instance.

**Parameters:**
- `model_path`: Path to the trained model checkpoint
- `device`: Device to use ("auto", "cuda", "cpu")
- `**kwargs`: Additional arguments passed to ImageClassifier

**Example:**

```python
from src.pipeline.infer import create_classifier

clf = create_classifier(
    model_path="checkpoints/best_model.pth",
    device="auto",
    class_names=["not_medical", "is_medical"]
)
```

## Model Requirements

The API expects PyTorch model checkpoints saved in one of these formats:

1. **Checkpoint dictionary** (recommended):
   ```python
   torch.save({
       'model_state_dict': model.state_dict(),
       'epoch': epoch,
       'best_acc': best_accuracy
   }, 'model.pth')
   ```

2. **State dict only**:
   ```python
   torch.save(model.state_dict(), 'model.pth')
   ```

The model architecture should be EfficientNet-B0 based with 2 output classes for binary classification.

## Preprocessing Pipeline

The API automatically applies the same preprocessing transforms used during training:

1. Resize to 224x224
2. Center crop to 224x224  
3. Convert to tensor
4. Normalize with ImageNet statistics

## Error Handling

The API includes robust error handling for common issues:

- **Missing model file**: Raises `FileNotFoundError`
- **Missing image files**: Issues warnings and skips invalid paths
- **Invalid class configuration**: Raises `ValueError`
- **Device errors**: Handles CUDA availability gracefully

## Performance Considerations

- **Batch Size**: Larger batch sizes improve GPU utilization but require more memory
- **Device Selection**: GPU inference is typically 5-10x faster than CPU
- **Image Loading**: The API loads images on-demand to manage memory usage
- **Preprocessing**: Preprocessing is applied on-the-fly during inference

## Example Usage Patterns

### Batch Processing

```python
# Process a directory of images
from pathlib import Path

image_dir = Path("data/test_images")
image_paths = list(image_dir.glob("*.jpg"))

clf = ImageClassifier("checkpoints/best_model.pth")
labels = clf.predict(image_paths, batch_size=64)

# Save results
results = pd.DataFrame({
    'image': [p.name for p in image_paths],
    'prediction': labels
})
results.to_csv("predictions.csv", index=False)
```

### Real-time Processing

```python
# Process images one at a time (e.g., from a camera feed)
clf = ImageClassifier("checkpoints/best_model.pth", device="cuda")

for image_path in image_stream:
    label = clf.predict_single(image_path)
    print(f"Image: {image_path}, Prediction: {label}")
```

### Model Comparison

```python
# Compare multiple models
models = {
    'model_v1': ImageClassifier("checkpoints/model_v1.pth"),
    'model_v2': ImageClassifier("checkpoints/model_v2.pth")
}

test_images = ["test1.jpg", "test2.jpg"]

for name, model in models.items():
    predictions = model.predict(test_images)
    print(f"{name}: {predictions}")
```

## Integration with Training Pipeline

The inference API is designed to work seamlessly with models trained using the training pipeline:

```python
# After training with src/model/train.py
# The best model checkpoint can be directly loaded:

clf = ImageClassifier("checkpoints/best_model.pth")
test_images = ["data/final/test/medical/medical_000344.jpg"]
prediction = clf.predict_single(test_images[0])
```

## Testing

Run the comprehensive test suite to verify the API functionality:

```bash
python src/pipeline/test_infer_api.py
```

The test suite includes:
- Basic functionality tests
- Error handling verification  
- API interface compliance
- Device handling tests
- Convenience function tests

## Troubleshooting

### Common Issues

1. **CUDA out of memory**: Reduce batch size
2. **Model loading errors**: Verify model file path and format
3. **Preprocessing errors**: Ensure images are valid RGB format
4. **Import errors**: Check that all dependencies are installed

### Performance Tips

1. Use GPU when available for better performance
2. Increase batch size for better GPU utilization (within memory limits)
3. Preload the model once and reuse for multiple predictions
4. Consider image preprocessing optimizations for very large datasets

## Dependencies

- PyTorch
- torchvision  
- PIL (Pillow)
- NumPy
- pathlib (standard library)
- warnings (standard library)
