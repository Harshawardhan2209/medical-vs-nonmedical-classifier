# Model Training and Evaluation

This directory contains the complete implementation for training and evaluating EfficientNet-B0 models for medical vs non-medical image classification.

## Features

### Training Script (`train.py`)
- **Pre-trained EfficientNet-B0**: Loads from torchvision with ImageNet weights
- **Custom Classifier Head**: 2-class linear layer for binary classification
- **Transfer Learning vs Full Fine-tuning**: Configurable training modes
- **Mixed Precision Training**: `torch.cuda.amp` for memory efficiency and speed
- **Early Stopping**: Prevents overfitting with patience-based stopping
- **Model Checkpointing**: Automatic saving of best models and periodic checkpoints
- **TensorBoard Integration**: Real-time logging of metrics and training curves
- **Data Augmentation**: Enhanced training with random transforms
- **Comprehensive Metrics**: Accuracy, precision, recall, F1-score tracking

### Evaluation Script (`evaluate.py`)
- Load and evaluate trained models
- Comprehensive metrics calculation
- Confusion matrix visualization
- Detailed classification reports
- Results export to files

### Example Configurations (`train_examples.py`)
- Pre-defined training configurations
- Easy-to-use command examples
- Documentation of all available options

## Quick Start

### 1. Basic Training (Transfer Learning)
```bash
# Transfer learning - freeze backbone, train only classifier (faster)
python src/model/train.py --transfer_learning --epochs 30 --batch_size 32
```

### 2. Advanced Training (Full Fine-tuning)
```bash
# Full fine-tuning - train all parameters (better accuracy)
python src/model/train.py --full_finetune --epochs 50 --batch_size 16 --learning_rate 0.0001
```

### 3. Quick Test Run
```bash
# Quick test with 5 epochs
python src/model/train.py --transfer_learning --epochs 5 --batch_size 8
```

### 4. Using Example Configurations
```bash
# Show all example commands
python src/model/train_examples.py --examples

# Run with predefined configuration
python src/model/train_examples.py --config transfer_learning
python src/model/train_examples.py --config full_finetune
python src/model/train_examples.py --config quick_test
```

## Training Arguments

### Data Arguments
- `--data_dir`: Path to dataset directory (default: `data/final`)
- `--batch_size`: Batch size for training (default: 32)
- `--num_workers`: Number of data loader workers (default: 4)

### Model Arguments
- `--transfer_learning`: Use transfer learning (freeze backbone)
- `--full_finetune`: Full fine-tuning (train all parameters)

### Training Arguments
- `--epochs`: Number of training epochs (default: 50)
- `--learning_rate`: Learning rate (default: 0.001)
- `--weight_decay`: Weight decay for regularization (default: 1e-4)

### Optimization Arguments
- `--use_amp`: Use automatic mixed precision (default: True)
- `--no_amp`: Disable automatic mixed precision

### Early Stopping Arguments
- `--early_stopping`: Use early stopping (default: True)
- `--patience`: Early stopping patience (default: 10)

### Checkpointing and Logging
- `--checkpoint_dir`: Directory to save checkpoints (default: `checkpoints`)
- `--log_dir`: TensorBoard log directory (default: `runs`)
- `--save_every`: Save checkpoint every N epochs (default: 5)

### Device
- `--device`: Device to use (cuda/cpu/auto, default: auto)

## Model Architecture

The `EfficientNetClassifier` class implements:

1. **Backbone**: Pre-trained EfficientNet-B0 from torchvision
2. **Classifier Head**: 
   - Dropout layer (p=0.2)
   - Linear layer (1280 → 2 classes)

### Transfer Learning Mode
- Freezes all backbone parameters
- Only trains the classifier head
- Faster training, good for limited data
- ~2,562 trainable parameters

### Full Fine-tuning Mode
- Trains all model parameters
- Better accuracy potential
- Requires more data and time
- ~5.3M trainable parameters

## Training Process

### Data Augmentation (Training)
- Resize to 256px
- Random resized crop to 224x224
- Random horizontal flip (p=0.5)
- Random rotation (±10 degrees)
- Color jitter (brightness, contrast, saturation, hue)
- ImageNet normalization

### Validation/Test Transforms
- Resize to 224px
- Center crop to 224x224
- ImageNet normalization

### Optimization
- **Optimizer**: Adam
- **Learning Rate Schedule**: StepLR (step_size=15, gamma=0.5)
- **Loss Function**: CrossEntropyLoss
- **Mixed Precision**: Enabled by default for efficiency

### Early Stopping
- Monitors validation loss
- Default patience: 10 epochs
- Restores best weights when stopping

## TensorBoard Monitoring

Start TensorBoard to monitor training:
```bash
tensorboard --logdir runs
```

Logged metrics include:
- Training and validation loss
- Training and validation accuracy
- Learning rate schedule
- Precision, recall, F1-score
- Test set evaluation

## Model Evaluation

### Evaluate a Trained Model
```bash
# Basic evaluation
python src/model/evaluate.py checkpoints/best_model.pth

# With plots and detailed output
python src/model/evaluate.py checkpoints/best_model.pth --save_plots --output_dir results
```

### Evaluation Features
- Comprehensive metrics (accuracy, precision, recall, F1)
- Confusion matrix visualization
- Detailed classification reports
- Results export to text files

## Output Structure

After training, you'll have:
```
checkpoints/
├── best_model.pth              # Best performing model
├── checkpoint_epoch_5.pth      # Periodic checkpoints
├── checkpoint_epoch_10.pth
└── accuracy_curves.png         # Exported training curves

runs/                           # TensorBoard logs
└── [timestamp]/
    ├── events.out.tfevents.*
    └── ...

evaluation_results/             # Evaluation outputs (if used)
├── confusion_matrix.png
└── evaluation_results.txt
```

## Expected Performance

Based on the medical vs non-medical image classification task:

### Transfer Learning (30 epochs)
- **Training Time**: ~15-30 minutes (GPU)
- **Expected Accuracy**: 85-92%
- **Use Case**: Quick prototyping, limited computational resources

### Full Fine-tuning (50 epochs)
- **Training Time**: ~45-90 minutes (GPU)
- **Expected Accuracy**: 88-95%
- **Use Case**: Production deployment, maximum accuracy

## Requirements

All dependencies are listed in the project's `requirements.txt`:
- PyTorch
- torchvision
- tensorboard
- scikit-learn
- matplotlib
- seaborn
- tqdm
- numpy

## Advanced Usage

### Custom Learning Rate Scheduling
```bash
# Lower learning rate for fine-tuning
python src/model/train.py --full_finetune --learning_rate 0.00005
```

### Custom Data Directory
```bash
# Use different dataset location
python src/model/train.py --transfer_learning --data_dir /path/to/my/data
```

### CPU Training (for testing)
```bash
# Force CPU usage
python src/model/train.py --transfer_learning --device cpu --epochs 2
```

### Disable Mixed Precision (for debugging)
```bash
# Disable AMP if you encounter issues
python src/model/train.py --transfer_learning --no_amp
```

## Troubleshooting

### Common Issues

1. **CUDA Out of Memory**
   - Reduce batch size: `--batch_size 16` or `--batch_size 8`
   - Use mixed precision: `--use_amp` (default)

2. **Slow Training**
   - Increase batch size if memory allows
   - Use more workers: `--num_workers 8`
   - Ensure GPU is being used

3. **Poor Performance**
   - Try full fine-tuning instead of transfer learning
   - Increase training epochs
   - Check data quality and class balance

4. **Import Errors**
   - Ensure you're running from the project root directory
   - Check that all requirements are installed

### Performance Tips

- Use GPU when available (automatic detection)
- Mixed precision training reduces memory usage by ~40%
- Transfer learning is 3-5x faster than full fine-tuning
- Batch size affects both speed and memory usage
- Early stopping prevents overfitting and saves time

## File Structure

```
src/model/
├── __init__.py
├── train.py              # Main training script
├── train_examples.py     # Example configurations
├── evaluate.py           # Model evaluation script
└── README.md            # This documentation
```

This implementation provides a complete, production-ready training pipeline for medical vs non-medical image classification using state-of-the-art techniques and best practices.
