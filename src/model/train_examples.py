"""
Example training configurations and utility script for medical vs non-medical classification.

This script provides example commands and configurations for different training scenarios.
"""

import os
import subprocess
import sys


def run_training(config_name: str, **kwargs):
    """
    Run training with predefined configuration.
    
    Args:
        config_name (str): Name of the configuration to use
        **kwargs: Additional arguments to override defaults
    """
    configs = {
        'transfer_learning': {
            'transfer_learning': True,
            'epochs': 30,
            'learning_rate': 0.001,
            'batch_size': 32,
            'patience': 10,
            'use_amp': True,
            'early_stopping': True
        },
        'full_finetune': {
            'full_finetune': True,
            'epochs': 50,
            'learning_rate': 0.0001,  # Lower learning rate for full fine-tuning
            'batch_size': 16,  # Smaller batch size for full fine-tuning
            'patience': 15,
            'use_amp': True,
            'early_stopping': True
        },
        'quick_test': {
            'transfer_learning': True,
            'epochs': 5,
            'learning_rate': 0.001,
            'batch_size': 8,
            'patience': 3,
            'use_amp': True,
            'early_stopping': True
        }
    }
    
    if config_name not in configs:
        raise ValueError(f"Unknown config: {config_name}. Available configs: {list(configs.keys())}")
    
    # Get base configuration
    config = configs[config_name].copy()
    
    # Override with any provided kwargs
    config.update(kwargs)
    
    # Build command
    script_path = os.path.join(os.path.dirname(__file__), 'train.py')
    cmd = [sys.executable, script_path]
    
    # Add arguments
    for key, value in config.items():
        if isinstance(value, bool) and value:
            cmd.append(f'--{key}')
        elif not isinstance(value, bool):
            cmd.extend([f'--{key}', str(value)])
    
    print(f"Running training with config '{config_name}':")
    print("Command:", ' '.join(cmd))
    print("-" * 50)
    
    # Run the command
    result = subprocess.run(cmd, capture_output=False)
    return result.returncode


def print_example_commands():
    """Print example training commands."""
    print("Example Training Commands for Medical vs Non-Medical Classification")
    print("=" * 70)
    
    print("\n1. Transfer Learning (Recommended for quick training):")
    print("python src/model/train.py --transfer_learning --epochs 30 --batch_size 32")
    
    print("\n2. Full Fine-tuning (Better accuracy, slower training):")
    print("python src/model/train.py --full_finetune --epochs 50 --batch_size 16 --learning_rate 0.0001")
    
    print("\n3. Quick test run (5 epochs):")
    print("python src/model/train.py --transfer_learning --epochs 5 --batch_size 8")
    
    print("\n4. Training with custom data directory:")
    print("python src/model/train.py --transfer_learning --data_dir /path/to/data")
    
    print("\n5. Training without mixed precision:")
    print("python src/model/train.py --transfer_learning --no_amp")
    
    print("\n6. Training without early stopping:")
    print("python src/model/train.py --transfer_learning --early_stopping False")
    
    print("\n7. Custom checkpoint and log directories:")
    print("python src/model/train.py --transfer_learning --checkpoint_dir ./my_checkpoints --log_dir ./my_logs")
    
    print("\nArgument Details:")
    print("=" * 50)
    print("--transfer_learning    : Freeze backbone, train only classifier (faster)")
    print("--full_finetune       : Train all parameters (better accuracy)")
    print("--epochs              : Number of training epochs (default: 50)")
    print("--batch_size          : Batch size (default: 32)")
    print("--learning_rate       : Learning rate (default: 0.001)")
    print("--use_amp             : Use mixed precision training (default: True)")
    print("--no_amp              : Disable mixed precision training")
    print("--early_stopping      : Use early stopping (default: True)")
    print("--patience            : Early stopping patience (default: 10)")
    print("--data_dir            : Path to dataset (default: data/final)")
    print("--checkpoint_dir      : Directory for checkpoints (default: checkpoints)")
    print("--log_dir             : Directory for TensorBoard logs (default: runs)")


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Example training configurations')
    parser.add_argument('--config', type=str, 
                       choices=['transfer_learning', 'full_finetune', 'quick_test'],
                       help='Predefined configuration to use')
    parser.add_argument('--examples', action='store_true',
                       help='Show example commands and exit')
    
    args, unknown_args = parser.parse_known_args()
    
    if args.examples:
        print_example_commands()
        sys.exit(0)
    
    if args.config:
        # Parse additional arguments
        additional_args = {}
        i = 0
        while i < len(unknown_args):
            if unknown_args[i].startswith('--'):
                key = unknown_args[i][2:]  # Remove --
                if i + 1 < len(unknown_args) and not unknown_args[i + 1].startswith('--'):
                    # Has value
                    value = unknown_args[i + 1]
                    # Try to convert to appropriate type
                    if value.lower() in ['true', 'false']:
                        additional_args[key] = value.lower() == 'true'
                    elif value.isdigit():
                        additional_args[key] = int(value)
                    else:
                        try:
                            additional_args[key] = float(value)
                        except ValueError:
                            additional_args[key] = value
                    i += 2
                else:
                    # Boolean flag
                    additional_args[key] = True
                    i += 1
            else:
                i += 1
        
        return_code = run_training(args.config, **additional_args)
        sys.exit(return_code)
    else:
        print_example_commands()
