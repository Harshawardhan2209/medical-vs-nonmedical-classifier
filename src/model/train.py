"""
Training script for medical vs non-medical image classification using EfficientNet-B0.

This script supports:
- Transfer learning vs full fine-tuning
- Mixed precision training with torch.cuda.amp
- Early stopping and checkpointing
- TensorBoard logging with accuracy curves export
"""

import argparse
import os
import time
from pathlib import Path
from typing import Dict, Tuple, Optional

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torchvision import datasets, models
import torchvision.transforms as transforms
from torch.cuda.amp import GradScaler, autocast
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from tqdm import tqdm

# Import custom transforms
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from preprocessing.transforms import get_train_transforms, get_val_transforms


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


class EarlyStopping:
    """Early stopping utility class."""
    
    def __init__(self, patience: int = 7, min_delta: float = 0.0, restore_best_weights: bool = True):
        """
        Initialize early stopping.
        
        Args:
            patience (int): Number of epochs to wait for improvement (default: 7)
            min_delta (float): Minimum change to qualify as improvement (default: 0.0)
            restore_best_weights (bool): Whether to restore best weights when stopping (default: True)
        """
        self.patience = patience
        self.min_delta = min_delta
        self.restore_best_weights = restore_best_weights
        self.best_loss = np.inf
        self.counter = 0
        self.best_weights = None
    
    def __call__(self, val_loss: float, model: nn.Module) -> bool:
        """
        Check if early stopping criteria is met.
        
        Args:
            val_loss (float): Current validation loss
            model (nn.Module): Model to potentially save weights from
        
        Returns:
            bool: True if training should stop, False otherwise
        """
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            if self.restore_best_weights:
                self.best_weights = model.state_dict().copy()
        else:
            self.counter += 1
            
        if self.counter >= self.patience:
            if self.restore_best_weights and self.best_weights is not None:
                model.load_state_dict(self.best_weights)
            return True
        return False


def load_datasets(data_dir: str, batch_size: int = 32, num_workers: int = 4) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Load train, validation, and test datasets.
    
    Args:
        data_dir (str): Path to data directory
        batch_size (int): Batch size for DataLoaders (default: 32)
        num_workers (int): Number of workers for DataLoaders (default: 4)
    
    Returns:
        Tuple[DataLoader, DataLoader, DataLoader]: Train, validation, and test DataLoaders
    """
    # Create enhanced training transforms with augmentations
    train_transforms = transforms.Compose([
        transforms.Resize(256),
        transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.05),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Use existing validation transforms (no augmentation)
    val_transforms = get_val_transforms()
    
    # Load datasets
    train_dataset = datasets.ImageFolder(
        root=os.path.join(data_dir, 'train'),
        transform=train_transforms
    )
    
    val_dataset = datasets.ImageFolder(
        root=os.path.join(data_dir, 'val'),
        transform=val_transforms
    )
    
    test_dataset = datasets.ImageFolder(
        root=os.path.join(data_dir, 'test'),
        transform=val_transforms
    )
    
    # Create DataLoaders
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, 
        num_workers=num_workers, pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )
    
    return train_loader, val_loader, test_loader


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Compute various classification metrics.
    
    Args:
        y_true (np.ndarray): True labels
        y_pred (np.ndarray): Predicted labels
    
    Returns:
        Dict[str, float]: Dictionary of metrics
    """
    return {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, average='weighted', zero_division=0),
        'recall': recall_score(y_true, y_pred, average='weighted', zero_division=0),
        'f1_score': f1_score(y_true, y_pred, average='weighted', zero_division=0)
    }


def train_epoch(model: nn.Module, train_loader: DataLoader, criterion: nn.Module, 
                optimizer: optim.Optimizer, scaler: GradScaler, device: torch.device,
                use_amp: bool = True) -> Tuple[float, float]:
    """
    Train the model for one epoch.
    
    Args:
        model (nn.Module): Model to train
        train_loader (DataLoader): Training data loader
        criterion (nn.Module): Loss function
        optimizer (optim.Optimizer): Optimizer
        scaler (GradScaler): Gradient scaler for mixed precision
        device (torch.device): Device to run on
        use_amp (bool): Whether to use automatic mixed precision
    
    Returns:
        Tuple[float, float]: Average loss and accuracy
    """
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(train_loader, desc="Training")
    
    for batch_idx, (inputs, targets) in enumerate(pbar):
        inputs, targets = inputs.to(device), targets.to(device)
        
        optimizer.zero_grad()
        
        if use_amp:
            with autocast():
                outputs = model(inputs)
                loss = criterion(outputs, targets)
            
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
        
        running_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += targets.size(0)
        correct += predicted.eq(targets.data).cpu().sum().item()
        
        # Update progress bar
        pbar.set_postfix({
            'Loss': f'{running_loss/(batch_idx+1):.4f}',
            'Acc': f'{100.*correct/total:.2f}%'
        })
    
    epoch_loss = running_loss / len(train_loader)
    epoch_acc = 100. * correct / total
    
    return epoch_loss, epoch_acc


def validate_epoch(model: nn.Module, val_loader: DataLoader, criterion: nn.Module, 
                   device: torch.device) -> Tuple[float, float, Dict[str, float]]:
    """
    Validate the model for one epoch.
    
    Args:
        model (nn.Module): Model to validate
        val_loader (DataLoader): Validation data loader
        criterion (nn.Module): Loss function
        device (torch.device): Device to run on
    
    Returns:
        Tuple[float, float, Dict[str, float]]: Loss, accuracy, and detailed metrics
    """
    model.eval()
    running_loss = 0.0
    all_targets = []
    all_predictions = []
    
    with torch.no_grad():
        pbar = tqdm(val_loader, desc="Validation")
        for inputs, targets in pbar:
            inputs, targets = inputs.to(device), targets.to(device)
            
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            
            all_targets.extend(targets.cpu().numpy())
            all_predictions.extend(predicted.cpu().numpy())
            
            pbar.set_postfix({'Loss': f'{running_loss/len(all_predictions):.4f}'})
    
    epoch_loss = running_loss / len(val_loader)
    
    # Convert to numpy arrays
    all_targets = np.array(all_targets)
    all_predictions = np.array(all_predictions)
    
    # Compute metrics
    metrics = compute_metrics(all_targets, all_predictions)
    
    return epoch_loss, metrics['accuracy'] * 100, metrics


def save_checkpoint(model: nn.Module, optimizer: optim.Optimizer, epoch: int, 
                   best_acc: float, checkpoint_dir: str, is_best: bool = False):
    """
    Save model checkpoint.
    
    Args:
        model (nn.Module): Model to save
        optimizer (optim.Optimizer): Optimizer state to save
        epoch (int): Current epoch
        best_acc (float): Best accuracy achieved
        checkpoint_dir (str): Directory to save checkpoints
        is_best (bool): Whether this is the best model so far
    """
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'best_acc': best_acc,
    }
    
    checkpoint_path = os.path.join(checkpoint_dir, f'checkpoint_epoch_{epoch}.pth')
    torch.save(checkpoint, checkpoint_path)
    
    if is_best:
        best_path = os.path.join(checkpoint_dir, 'best_model.pth')
        torch.save(checkpoint, best_path)
        print(f"New best model saved with accuracy: {best_acc:.2f}%")


def export_tensorboard_curves(log_dir: str, output_dir: str):
    """
    Export accuracy curves from TensorBoard logs to files.
    
    Args:
        log_dir (str): TensorBoard log directory
        output_dir (str): Directory to save exported curves
    """
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        import matplotlib.pyplot as plt
        
        os.makedirs(output_dir, exist_ok=True)
        
        event_acc = EventAccumulator(log_dir)
        event_acc.Reload()
        
        # Get scalar summaries
        scalars = event_acc.Tags()['scalars']
        
        # Create plots for training and validation accuracy
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        if 'Accuracy/Train' in scalars:
            train_acc = event_acc.Scalars('Accuracy/Train')
            epochs = [s.step for s in train_acc]
            values = [s.value for s in train_acc]
            ax1.plot(epochs, values, 'b-', label='Training Accuracy')
            ax1.set_title('Training Accuracy')
            ax1.set_xlabel('Epoch')
            ax1.set_ylabel('Accuracy (%)')
            ax1.grid(True)
        
        if 'Accuracy/Validation' in scalars:
            val_acc = event_acc.Scalars('Accuracy/Validation')
            epochs = [s.step for s in val_acc]
            values = [s.value for s in val_acc]
            ax2.plot(epochs, values, 'r-', label='Validation Accuracy')
            ax2.set_title('Validation Accuracy')
            ax2.set_xlabel('Epoch')
            ax2.set_ylabel('Accuracy (%)')
            ax2.grid(True)
        
        # Save plot
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'accuracy_curves.png'), dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Accuracy curves exported to {output_dir}/accuracy_curves.png")
        
    except ImportError:
        print("Warning: Could not import tensorboard event processing. Curves not exported.")
    except Exception as e:
        print(f"Warning: Could not export curves: {e}")


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description='Train EfficientNet-B0 for medical vs non-medical classification')
    
    # Data arguments
    parser.add_argument('--data_dir', type=str, default='data/final',
                        help='Path to dataset directory (default: data/final)')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size for training (default: 32)')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of data loader workers (default: 4)')
    
    # Model arguments
    parser.add_argument('--transfer_learning', action='store_true',
                        help='Use transfer learning (freeze backbone, only train classifier)')
    parser.add_argument('--full_finetune', action='store_true',
                        help='Full fine-tuning (train all parameters)')
    
    # Training arguments
    parser.add_argument('--epochs', type=int, default=50,
                        help='Number of training epochs (default: 50)')
    parser.add_argument('--learning_rate', type=float, default=0.001,
                        help='Learning rate (default: 0.001)')
    parser.add_argument('--weight_decay', type=float, default=1e-4,
                        help='Weight decay (default: 1e-4)')
    
    # Mixed precision and optimization
    parser.add_argument('--use_amp', action='store_true', default=True,
                        help='Use automatic mixed precision (default: True)')
    parser.add_argument('--no_amp', action='store_false', dest='use_amp',
                        help='Disable automatic mixed precision')
    
    # Early stopping
    parser.add_argument('--early_stopping', action='store_true', default=True,
                        help='Use early stopping (default: True)')
    parser.add_argument('--patience', type=int, default=10,
                        help='Early stopping patience (default: 10)')
    
    # Checkpointing and logging
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints',
                        help='Directory to save checkpoints (default: checkpoints)')
    parser.add_argument('--log_dir', type=str, default='runs',
                        help='TensorBoard log directory (default: runs)')
    parser.add_argument('--save_every', type=int, default=5,
                        help='Save checkpoint every N epochs (default: 5)')
    
    # Device
    parser.add_argument('--device', type=str, default='auto',
                        help='Device to use (cuda/cpu/auto, default: auto)')
    
    args = parser.parse_args()
    
    # Validate arguments
    if args.transfer_learning and args.full_finetune:
        raise ValueError("Cannot use both --transfer_learning and --full_finetune flags")
    
    if not args.transfer_learning and not args.full_finetune:
        print("Neither transfer learning nor full fine-tuning specified. Using transfer learning by default.")
        args.transfer_learning = True
    
    # Setup device
    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
    
    print(f"Using device: {device}")
    
    # Create directories
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)
    
    # Setup TensorBoard writer
    writer = SummaryWriter(args.log_dir)
    
    # Load datasets
    print("Loading datasets...")
    train_loader, val_loader, test_loader = load_datasets(
        args.data_dir, args.batch_size, args.num_workers
    )
    
    print(f"Training samples: {len(train_loader.dataset)}")
    print(f"Validation samples: {len(val_loader.dataset)}")
    print(f"Test samples: {len(test_loader.dataset)}")
    print(f"Classes: {train_loader.dataset.classes}")
    
    # Initialize model
    model = EfficientNetClassifier(num_classes=2, pretrained=True)
    
    # Configure for transfer learning or full fine-tuning
    if args.transfer_learning:
        print("Using transfer learning - freezing backbone parameters")
        # Freeze all parameters in the backbone except classifier
        for name, param in model.backbone.named_parameters():
            if 'classifier' not in name:
                param.requires_grad = False
        
        # Only count trainable parameters
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"Trainable parameters: {trainable_params:,}")
        
    elif args.full_finetune:
        print("Using full fine-tuning - training all parameters")
        for param in model.parameters():
            param.requires_grad = True
        
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"Trainable parameters: {trainable_params:,}")
    
    model = model.to(device)
    
    # Setup loss function and optimizer
    criterion = nn.CrossEntropyLoss()
    
    # Use different learning rates for transfer learning vs full fine-tuning
    if args.transfer_learning:
        optimizer = optim.Adam(
            [p for p in model.parameters() if p.requires_grad], 
            lr=args.learning_rate, weight_decay=args.weight_decay
        )
    else:
        # Lower learning rate for full fine-tuning
        optimizer = optim.Adam(
            model.parameters(), 
            lr=args.learning_rate * 0.1, weight_decay=args.weight_decay
        )
    
    # Setup learning rate scheduler
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=15, gamma=0.5)
    
    # Setup mixed precision scaler
    scaler = GradScaler() if args.use_amp else None
    
    # Setup early stopping
    early_stopping = EarlyStopping(patience=args.patience) if args.early_stopping else None
    
    # Training loop
    best_acc = 0.0
    start_time = time.time()
    
    print(f"\nStarting training for {args.epochs} epochs...")
    print(f"Mixed precision: {args.use_amp}")
    print(f"Early stopping: {args.early_stopping}")
    if args.early_stopping:
        print(f"Patience: {args.patience}")
    print("-" * 50)
    
    for epoch in range(args.epochs):
        print(f'\nEpoch {epoch+1}/{args.epochs}')
        print('-' * 40)
        
        # Train
        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, scaler, device, args.use_amp
        )
        
        # Validate
        val_loss, val_acc, val_metrics = validate_epoch(
            model, val_loader, criterion, device
        )
        
        # Update learning rate
        scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']
        
        # Log metrics
        writer.add_scalar('Loss/Train', train_loss, epoch)
        writer.add_scalar('Loss/Validation', val_loss, epoch)
        writer.add_scalar('Accuracy/Train', train_acc, epoch)
        writer.add_scalar('Accuracy/Validation', val_acc, epoch)
        writer.add_scalar('Learning_Rate', current_lr, epoch)
        
        for metric_name, metric_value in val_metrics.items():
            writer.add_scalar(f'Metrics/{metric_name.title()}', metric_value, epoch)
        
        # Print epoch results
        print(f'Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%')
        print(f'Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%')
        print(f'Val Precision: {val_metrics["precision"]:.4f}, Val Recall: {val_metrics["recall"]:.4f}, Val F1: {val_metrics["f1_score"]:.4f}')
        print(f'Learning Rate: {current_lr:.6f}')
        
        # Save checkpoint
        is_best = val_acc > best_acc
        if is_best:
            best_acc = val_acc
        
        if (epoch + 1) % args.save_every == 0 or is_best:
            save_checkpoint(model, optimizer, epoch, best_acc, args.checkpoint_dir, is_best)
        
        # Early stopping check
        if early_stopping:
            if early_stopping(val_loss, model):
                print(f'\nEarly stopping triggered after {epoch+1} epochs')
                break
    
    # Training completed
    training_time = time.time() - start_time
    print(f'\nTraining completed in {training_time:.2f} seconds')
    print(f'Best validation accuracy: {best_acc:.2f}%')
    
    # Final evaluation on test set
    print('\nEvaluating on test set...')
    test_loss, test_acc, test_metrics = validate_epoch(model, test_loader, criterion, device)
    
    print(f'Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.2f}%')
    print(f'Test Precision: {test_metrics["precision"]:.4f}, Test Recall: {test_metrics["recall"]:.4f}, Test F1: {test_metrics["f1_score"]:.4f}')
    
    # Log test metrics
    writer.add_scalar('Test/Loss', test_loss, 0)
    writer.add_scalar('Test/Accuracy', test_acc, 0)
    for metric_name, metric_value in test_metrics.items():
        writer.add_scalar(f'Test/{metric_name.title()}', metric_value, 0)
    
    # Export accuracy curves
    export_tensorboard_curves(args.log_dir, args.checkpoint_dir)
    
    # Close TensorBoard writer
    writer.close()
    
    print(f'\nTraining logs saved to: {args.log_dir}')
    print(f'Checkpoints saved to: {args.checkpoint_dir}')
    print('Training completed successfully!')


if __name__ == '__main__':
    main()
