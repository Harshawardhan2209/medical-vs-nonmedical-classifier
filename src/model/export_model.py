"""
Export the best trained model to the specified format and location.

This script exports the best model checkpoint to a production-ready format
with class index mapping JSON file.
"""

import argparse
import json
import os
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

import torch
from model.train import EfficientNetClassifier
from torchvision import datasets


def export_model(checkpoint_path: str, output_path: str, data_dir: str = "data/final"):
    """
    Export the best model to the specified location with class mapping.
    
    Args:
        checkpoint_path (str): Path to the model checkpoint
        output_path (str): Path where to save the exported model
        data_dir (str): Path to data directory to get class names
    """
    # Load the checkpoint to get model state
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Initialize model
    model = EfficientNetClassifier(num_classes=2, pretrained=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # Get class names from dataset
    train_dataset = datasets.ImageFolder(root=os.path.join(data_dir, 'train'))
    class_names = train_dataset.classes
    class_to_idx = train_dataset.class_to_idx
    
    # Create class index mapping
    class_mapping = {
        'class_to_idx': class_to_idx,
        'idx_to_class': {v: k for k, v in class_to_idx.items()},
        'classes': class_names,
        'num_classes': len(class_names)
    }
    
    print(f"Class mapping: {class_mapping}")
    
    # Create output directory if it doesn't exist
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Save the model state dict
    torch.save({
        'model_state_dict': model.state_dict(),
        'model_architecture': 'EfficientNet-B0',
        'num_classes': len(class_names),
        'class_mapping': class_mapping,
        'training_info': {
            'epoch': checkpoint.get('epoch', 'N/A'),
            'best_acc': checkpoint.get('best_acc', 'N/A'),
            'optimizer_state_dict': checkpoint.get('optimizer_state_dict', None)
        }
    }, output_path)
    
    # Save class mapping as separate JSON file
    json_path = output_path.replace('.pt', '_class_mapping.json')
    with open(json_path, 'w') as f:
        json.dump(class_mapping, f, indent=2)
    
    print(f"Model exported to: {output_path}")
    print(f"Class mapping saved to: {json_path}")
    
    # Print model summary
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"\nModel Summary:")
    print(f"Architecture: EfficientNet-B0")
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Classes: {class_names}")
    print(f"Input size: 224x224x3")
    
    return output_path, json_path


def main():
    """Main export function."""
    parser = argparse.ArgumentParser(description='Export trained EfficientNet-B0 model')
    
    parser.add_argument('checkpoint_path', type=str,
                       help='Path to model checkpoint')
    parser.add_argument('--output_path', type=str, 
                       default='models/efficientnet_med_nonmed.pt',
                       help='Path to save the exported model')
    parser.add_argument('--data_dir', type=str, default='data/final',
                       help='Path to dataset directory (default: data/final)')
    
    args = parser.parse_args()
    
    # Check if checkpoint exists
    if not os.path.exists(args.checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint_path}")
    
    # Export model
    print("Exporting model...")
    model_path, json_path = export_model(
        args.checkpoint_path, 
        args.output_path, 
        args.data_dir
    )
    
    print(f"\nExport completed successfully!")
    print(f"Model file: {model_path}")
    print(f"Class mapping file: {json_path}")


if __name__ == '__main__':
    main()
