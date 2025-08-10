"""
Example usage of the ImageClassifier unified preprocessing & inference API.

This script demonstrates how to use the ImageClassifier for inference on medical
vs non-medical images. It shows both single image and batch processing examples.
"""

import sys
import os
from pathlib import Path

# Add src to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from pipeline.infer import ImageClassifier, create_classifier


def example_basic_usage():
    """
    Basic usage example showing simple inference.
    
    Note: This example assumes you have a trained model checkpoint.
    """
    print("=== Basic Usage Example ===")
    
    # Initialize classifier (adjust model path as needed)
    model_path = "checkpoints/best_model.pth"  # Update this path
    
    try:
        clf = ImageClassifier(model_path, device="cuda")
        
        # Example image paths (you'll need to update these)
        image_paths = [
            "data/final/test/medical/medical_000344.jpg",
            "data/final/test/nonmedical/nonmedical_000009.jpg"
        ]
        
        # Simple prediction - returns list of labels
        labels = clf.predict(image_paths, batch_size=32)
        print(f"Predictions: {labels}")
        
    except FileNotFoundError:
        print("Model file not found. Please train a model first or update the path.")
    except Exception as e:
        print(f"Error: {e}")


def example_detailed_predictions():
    """
    Example showing detailed predictions with probabilities and confidences.
    """
    print("\n=== Detailed Predictions Example ===")
    
    model_path = "checkpoints/best_model.pth"  # Update this path
    
    try:
        clf = ImageClassifier(model_path, device="auto")
        
        # Example image paths
        image_paths = [
            "data/final/test/medical/medical_000344.jpg",
            "data/final/test/nonmedical/nonmedical_000009.jpg"
        ]
        
        # Get detailed predictions with probabilities and confidences
        results = clf.predict(
            image_paths,
            batch_size=16,
            return_probabilities=True,
            return_confidence=True
        )
        
        # Display results
        for i, (label, path, prob, conf) in enumerate(zip(
            results['labels'], 
            results['paths'], 
            results['probabilities'], 
            results['confidences']
        )):
            print(f"\nImage {i+1}: {Path(path).name}")
            print(f"  Predicted: {label}")
            print(f"  Confidence: {conf:.4f}")
            print(f"  Probabilities: {dict(zip(clf.class_names, prob))}")
            
    except FileNotFoundError:
        print("Model file not found. Please train a model first or update the path.")
    except Exception as e:
        print(f"Error: {e}")


def example_single_image():
    """
    Example showing single image prediction.
    """
    print("\n=== Single Image Prediction Example ===")
    
    model_path = "checkpoints/best_model.pth"  # Update this path
    
    try:
        clf = ImageClassifier(model_path, device="auto")
        
        # Predict single image
        image_path = "data/final/test/medical/medical_000344.jpg"
        
        # Simple prediction
        label = clf.predict_single(image_path)
        print(f"Simple prediction: {label}")
        
        # Detailed prediction
        result = clf.predict_single(
            image_path,
            return_probabilities=True,
            return_confidence=True
        )
        
        print(f"Detailed prediction:")
        print(f"  Label: {result['label']}")
        print(f"  Confidence: {result['confidence']:.4f}")
        print(f"  Probabilities: {dict(zip(clf.class_names, result['probabilities']))}")
        
    except FileNotFoundError:
        print("Model file not found. Please train a model first or update the path.")
    except Exception as e:
        print(f"Error: {e}")


def example_model_info():
    """
    Example showing how to get model information.
    """
    print("\n=== Model Information Example ===")
    
    model_path = "checkpoints/best_model.pth"  # Update this path
    
    try:
        clf = ImageClassifier(model_path, device="auto")
        
        # Get model information
        info = clf.get_model_info()
        
        print("Model Information:")
        for key, value in info.items():
            print(f"  {key}: {value}")
            
    except FileNotFoundError:
        print("Model file not found. Please train a model first or update the path.")
    except Exception as e:
        print(f"Error: {e}")


def example_convenience_function():
    """
    Example using the convenience function to create a classifier.
    """
    print("\n=== Convenience Function Example ===")
    
    model_path = "checkpoints/best_model.pth"  # Update this path
    
    try:
        # Using the convenience function
        clf = create_classifier(
            model_path=model_path,
            device="auto",
            class_names=['nonmedical', 'medical'],  # Custom class names
            confidence_threshold=0.8  # Custom threshold
        )
        
        print(f"Classifier created: {clf}")
        
        # Use the classifier
        image_path = "data/final/test/medical/medical_000344.jpg"
        label = clf.predict_single(image_path)
        print(f"Prediction: {label}")
        
    except FileNotFoundError:
        print("Model file not found. Please train a model first or update the path.")
    except Exception as e:
        print(f"Error: {e}")


def example_batch_processing():
    """
    Example showing batch processing with different batch sizes.
    """
    print("\n=== Batch Processing Example ===")
    
    model_path = "checkpoints/best_model.pth"  # Update this path
    
    try:
        clf = ImageClassifier(model_path, device="auto")
        
        # Get some test images
        test_dir = Path("data/final/test")
        if test_dir.exists():
            # Collect some image paths
            image_paths = []
            for class_dir in test_dir.iterdir():
                if class_dir.is_dir():
                    for img_file in class_dir.glob("*.jpg"):
                        image_paths.append(img_file)
                        if len(image_paths) >= 10:  # Limit to 10 images
                            break
                    if len(image_paths) >= 10:
                        break
            
            if image_paths:
                print(f"Processing {len(image_paths)} images...")
                
                # Batch processing
                labels = clf.predict(image_paths, batch_size=4)
                
                # Display results
                for path, label in zip(image_paths, labels):
                    print(f"  {path.name}: {label}")
            else:
                print("No test images found")
        else:
            print("Test directory not found")
            
    except FileNotFoundError:
        print("Model file not found. Please train a model first or update the path.")
    except Exception as e:
        print(f"Error: {e}")


def main():
    """
    Run all examples.
    """
    print("ImageClassifier API Examples")
    print("=" * 50)
    
    example_basic_usage()
    example_detailed_predictions()
    example_single_image()
    example_model_info()
    example_convenience_function()
    example_batch_processing()
    
    print("\n" + "=" * 50)
    print("Examples completed!")
    print("\nNote: To run these examples successfully, you need:")
    print("1. A trained model checkpoint (e.g., checkpoints/best_model.pth)")
    print("2. Test images in the data/final/test directory")
    print("3. Update the paths in the examples to match your setup")


if __name__ == "__main__":
    main()
