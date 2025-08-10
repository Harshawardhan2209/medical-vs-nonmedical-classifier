"""
Evaluation script for trained medical vs non-medical classification models.

This script loads trained models and evaluates them on test datasets.
"""

import argparse
import os
from typing import Dict, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.metrics import classification_report, roc_auc_score
import matplotlib.pyplot as plt
import seaborn as sns
import time

# Import custom modules
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from preprocessing.transforms import get_val_transforms
from model.train import EfficientNetClassifier


def load_model(checkpoint_path: str, device: torch.device) -> EfficientNetClassifier:
    """
    Load a trained model from checkpoint.
    
    Args:
        checkpoint_path (str): Path to the model checkpoint
        device (torch.device): Device to load the model on
    
    Returns:
        EfficientNetClassifier: Loaded model
    """
    # Initialize model
    model = EfficientNetClassifier(num_classes=2, pretrained=False)
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    model = model.to(device)
    model.eval()
    
    print(f"Model loaded from {checkpoint_path}")
    if 'epoch' in checkpoint:
        print(f"Checkpoint from epoch: {checkpoint['epoch']}")
    if 'best_acc' in checkpoint:
        print(f"Best validation accuracy: {checkpoint['best_acc']:.2f}%")
    
    return model


def load_test_dataset(data_dir: str, batch_size: int = 32) -> DataLoader:
    """
    Load test dataset.
    
    Args:
        data_dir (str): Path to data directory
        batch_size (int): Batch size for DataLoader
    
    Returns:
        DataLoader: Test DataLoader
    """
    transform = get_val_transforms()
    
    test_dataset = datasets.ImageFolder(
        root=os.path.join(data_dir, 'test'),
        transform=transform
    )
    
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=4, pin_memory=True
    )
    
    return test_loader


def evaluate_model(model: nn.Module, test_loader: DataLoader, 
                  device: torch.device) -> Tuple[Dict[str, float], np.ndarray, np.ndarray]:
    """
    Evaluate model on test dataset.
    
    Args:
        model (nn.Module): Model to evaluate
        test_loader (DataLoader): Test data loader
        device (torch.device): Device to run on
    
    Returns:
        Tuple containing metrics dict, true labels, and predicted labels
    """
    model.eval()
    all_targets = []
    all_predictions = []
    all_probabilities = []
    
    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            
            outputs = model(inputs)
            probabilities = torch.softmax(outputs, dim=1)
            _, predicted = torch.max(outputs, 1)
            
            all_targets.extend(targets.cpu().numpy())
            all_predictions.extend(predicted.cpu().numpy())
            all_probabilities.extend(probabilities.cpu().numpy())
    
    # Convert to numpy arrays
    all_targets = np.array(all_targets)
    all_predictions = np.array(all_predictions)
    all_probabilities = np.array(all_probabilities)
    
    # Compute metrics including ROC-AUC
    metrics = {
        'accuracy': accuracy_score(all_targets, all_predictions),
        'precision': precision_score(all_targets, all_predictions, average='weighted', zero_division=0),
        'recall': recall_score(all_targets, all_predictions, average='weighted', zero_division=0),
        'f1_score': f1_score(all_targets, all_predictions, average='weighted', zero_division=0),
        'roc_auc': roc_auc_score(all_targets, all_probabilities[:, 1])  # Use probability of positive class
    }
    
    return metrics, all_targets, all_predictions, all_probabilities


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, 
                         class_names: list, output_path: str = None):
    """
    Plot confusion matrix.
    
    Args:
        y_true (np.ndarray): True labels
        y_pred (np.ndarray): Predicted labels
        class_names (list): List of class names
        output_path (str): Path to save the plot (optional)
    """
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Confusion matrix saved to: {output_path}")
    
    plt.show()


def measure_inference_latency(model: nn.Module, test_loader: DataLoader, 
                              device: torch.device, num_samples: int = 500) -> float:
    """
    Measure average inference latency over a specified number of images.
    
    Args:
        model (nn.Module): Model to evaluate
        test_loader (DataLoader): Test data loader
        device (torch.device): Device to run on
        num_samples (int): Number of samples to measure latency over
    
    Returns:
        float: Average inference latency in milliseconds per image
    """
    model.eval()
    latencies = []
    sample_count = 0
    
    with torch.no_grad():
        for inputs, _ in test_loader:
            inputs = inputs.to(device)
            
            # Measure latency for each image in the batch
            for i in range(inputs.size(0)):
                if sample_count >= num_samples:
                    break
                    
                single_input = inputs[i:i+1]  # Single image batch
                
                # Measure inference time
                start_time = time.time()
                _ = model(single_input)
                end_time = time.time()
                
                latencies.append((end_time - start_time) * 1000)  # Convert to milliseconds
                sample_count += 1
            
            if sample_count >= num_samples:
                break
    
    avg_latency = np.mean(latencies)
    return avg_latency


def print_detailed_metrics(metrics: Dict[str, float], y_true: np.ndarray, 
                          y_pred: np.ndarray, class_names: list):
    """
    Print detailed evaluation metrics.
    
    Args:
        metrics (Dict[str, float]): Overall metrics
        y_true (np.ndarray): True labels
        y_pred (np.ndarray): Predicted labels
        class_names (list): List of class names
    """
    print("=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    
    print(f"\nOverall Metrics:")
    print(f"Accuracy:  {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1-Score:  {metrics['f1_score']:.4f}")
    print(f"ROC-AUC:   {metrics['roc_auc']:.4f}")
    
    print(f"\nDetailed Classification Report:")
    print("-" * 60)
    print(classification_report(y_true, y_pred, target_names=class_names))
    
    print(f"\nConfusion Matrix:")
    print("-" * 30)
    cm = confusion_matrix(y_true, y_pred)
    print("True\\Pred", end="")
    for name in class_names:
        print(f"{name:>12}", end="")
    print()
    
    for i, true_name in enumerate(class_names):
        print(f"{true_name:<9}", end="")
        for j in range(len(class_names)):
            print(f"{cm[i, j]:>12}", end="")
        print()


def main():
    """Main evaluation function."""
    parser = argparse.ArgumentParser(description='Evaluate trained EfficientNet-B0 model')
    
    parser.add_argument('checkpoint_path', type=str,
                       help='Path to model checkpoint')
    parser.add_argument('--data_dir', type=str, default='data/final',
                       help='Path to dataset directory (default: data/final)')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size for evaluation (default: 32)')
    parser.add_argument('--output_dir', type=str, default='evaluation_results',
                       help='Directory to save evaluation results (default: evaluation_results)')
    parser.add_argument('--device', type=str, default='auto',
                       help='Device to use (cuda/cpu/auto, default: auto)')
    parser.add_argument('--save_plots', action='store_true',
                       help='Save plots to output directory')
    
    args = parser.parse_args()
    
    # Setup device
    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
    
    print(f"Using device: {device}")
    
    # Create output directory
    if args.save_plots:
        os.makedirs(args.output_dir, exist_ok=True)
    
    # Check if checkpoint exists
    if not os.path.exists(args.checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint_path}")
    
    # Load model
    print("Loading model...")
    model = load_model(args.checkpoint_path, device)
    
    # Load test dataset
    print("Loading test dataset...")
    test_loader = load_test_dataset(args.data_dir, args.batch_size)
    
    print(f"Test samples: {len(test_loader.dataset)}")
    print(f"Classes: {test_loader.dataset.classes}")
    
    # Evaluate model
    print("\nEvaluating model...")
    metrics, y_true, y_pred, y_prob = evaluate_model(model, test_loader, device)
    
    # Measure inference latency
    print("\nMeasuring inference latency over 500 images...")
    avg_latency = measure_inference_latency(model, test_loader, device, num_samples=500)
    metrics['avg_latency_ms'] = avg_latency
    
    # Print results
    print_detailed_metrics(metrics, y_true, y_pred, test_loader.dataset.classes)
    print(f"\nInference Latency:")
    print(f"Average latency per image: {avg_latency:.2f} ms")
    
    # Plot confusion matrix
    if args.save_plots:
        cm_path = os.path.join(args.output_dir, 'confusion_matrix.png')
        plot_confusion_matrix(y_true, y_pred, test_loader.dataset.classes, cm_path)
    else:
        plot_confusion_matrix(y_true, y_pred, test_loader.dataset.classes)
    
    # Save detailed results to file
    if args.save_plots:
        results_path = os.path.join(args.output_dir, 'evaluation_results.txt')
        with open(results_path, 'w') as f:
            f.write("EVALUATION RESULTS\n")
            f.write("=" * 60 + "\n\n")
            f.write(f"Checkpoint: {args.checkpoint_path}\n")
            f.write(f"Dataset: {args.data_dir}\n")
            f.write(f"Device: {device}\n\n")
            
            f.write(f"Overall Metrics:\n")
            f.write(f"Accuracy:  {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)\n")
            f.write(f"Precision: {metrics['precision']:.4f}\n")
            f.write(f"Recall:    {metrics['recall']:.4f}\n")
            f.write(f"F1-Score:  {metrics['f1_score']:.4f}\n")
            f.write(f"ROC-AUC:   {metrics['roc_auc']:.4f}\n")
            f.write(f"Inference Latency: {metrics['avg_latency_ms']:.2f} ms per image (avg over 500 images)\n\n")
            
            f.write("Detailed Classification Report:\n")
            f.write("-" * 60 + "\n")
            f.write(classification_report(y_true, y_pred, target_names=test_loader.dataset.classes))
            f.write("\n")
        
        print(f"\nDetailed results saved to: {results_path}")
    
    print(f"\nEvaluation completed successfully!")
    return metrics['accuracy']


if __name__ == '__main__':
    main()
