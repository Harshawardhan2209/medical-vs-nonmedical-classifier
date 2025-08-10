"""
Test script for the ImageClassifier API.

This script tests the API functionality without requiring a trained model
by creating a dummy model and testing the interface.
"""

import sys
import os
import tempfile
from pathlib import Path

# Add src to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

import torch
import torch.nn as nn
from PIL import Image
import numpy as np

from pipeline.infer import ImageClassifier, EfficientNetClassifier, create_classifier


def create_dummy_model(save_path: str):
    """
    Create a dummy trained model for testing purposes.
    
    Args:
        save_path (str): Path to save the dummy model
    """
    model = EfficientNetClassifier(num_classes=2, pretrained=False)
    
    # Create a simple checkpoint dictionary
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'epoch': 10,
        'best_acc': 85.5
    }
    
    torch.save(checkpoint, save_path)
    print(f"Dummy model saved to: {save_path}")


def create_dummy_images(temp_dir: str, num_images: int = 3):
    """
    Create dummy test images.
    
    Args:
        temp_dir (str): Directory to save images
        num_images (int): Number of images to create
        
    Returns:
        List[str]: Paths to created images
    """
    temp_path = Path(temp_dir)
    temp_path.mkdir(exist_ok=True)
    
    image_paths = []
    
    for i in range(num_images):
        # Create a random RGB image
        image_array = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
        image = Image.fromarray(image_array)
        
        image_path = temp_path / f"test_image_{i}.jpg"
        image.save(image_path)
        image_paths.append(str(image_path))
    
    return image_paths


def test_basic_functionality():
    """Test basic functionality of the ImageClassifier."""
    print("=== Testing Basic Functionality ===")
    
    with tempfile.TemporaryDirectory() as temp_dir:
        # Create dummy model
        model_path = os.path.join(temp_dir, "test_model.pth")
        create_dummy_model(model_path)
        
        # Create dummy images
        image_paths = create_dummy_images(temp_dir, 3)
        
        try:
            # Initialize classifier
            clf = ImageClassifier(model_path, device="cpu")
            
            # Test basic prediction
            labels = clf.predict(image_paths, batch_size=2)
            print(f"✓ Basic prediction successful: {labels}")
            
            # Test single image prediction
            single_label = clf.predict_single(image_paths[0])
            print(f"✓ Single image prediction successful: {single_label}")
            
            # Test detailed predictions
            results = clf.predict(
                image_paths,
                batch_size=2,
                return_probabilities=True,
                return_confidence=True
            )
            print(f"✓ Detailed predictions successful")
            print(f"  Labels: {results['labels']}")
            print(f"  Confidences: {[f'{c:.4f}' for c in results['confidences']]}")
            
            # Test model info
            info = clf.get_model_info()
            print(f"✓ Model info retrieval successful")
            print(f"  Classes: {info['class_names']}")
            print(f"  Total parameters: {info['total_parameters']:,}")
            
            return True
            
        except Exception as e:
            print(f"✗ Error in basic functionality test: {e}")
            return False


def test_convenience_function():
    """Test the convenience function."""
    print("\n=== Testing Convenience Function ===")
    
    with tempfile.TemporaryDirectory() as temp_dir:
        # Create dummy model
        model_path = os.path.join(temp_dir, "test_model.pth")
        create_dummy_model(model_path)
        
        # Create dummy images
        image_paths = create_dummy_images(temp_dir, 2)
        
        try:
            # Test convenience function
            clf = create_classifier(
                model_path=model_path,
                device="cpu",
                class_names=["not_medical", "is_medical"],
                confidence_threshold=0.7
            )
            
            # Test prediction
            label = clf.predict_single(image_paths[0])
            print(f"✓ Convenience function successful: {label}")
            
            # Verify custom class names
            info = clf.get_model_info()
            assert info['class_names'] == ["not_medical", "is_medical"]
            print(f"✓ Custom class names working: {info['class_names']}")
            
            return True
            
        except Exception as e:
            print(f"✗ Error in convenience function test: {e}")
            return False


def test_error_handling():
    """Test error handling."""
    print("\n=== Testing Error Handling ===")
    
    with tempfile.TemporaryDirectory() as temp_dir:
        success_count = 0
        
        # Test 1: Non-existent model file
        try:
            clf = ImageClassifier("non_existent_model.pth", device="cpu")
            print("✗ Should have raised FileNotFoundError")
        except FileNotFoundError:
            print("✓ FileNotFoundError handled correctly")
            success_count += 1
        except Exception as e:
            print(f"✗ Unexpected error: {e}")
        
        # Test 2: Non-existent image file (with valid model)
        model_path = os.path.join(temp_dir, "test_model.pth")
        create_dummy_model(model_path)
        
        try:
            clf = ImageClassifier(model_path, device="cpu")
            # This should warn about missing files but not crash
            labels = clf.predict(["non_existent_image.jpg"], batch_size=1)
            print(f"✗ Should have raised ValueError for no valid paths")
        except ValueError as e:
            if "No valid image paths" in str(e):
                print("✓ Missing image file handled correctly")
                success_count += 1
            else:
                print(f"✗ Unexpected ValueError: {e}")
        except Exception as e:
            print(f"✗ Unexpected error: {e}")
        
        # Test 3: Invalid class names length
        try:
            clf = ImageClassifier(
                model_path, 
                device="cpu",
                class_names=["class1", "class2", "class3"],  # 3 names for 2-class model
                num_classes=2
            )
            print("✗ Should have raised ValueError for mismatched class names")
        except ValueError as e:
            if "must match num_classes" in str(e):
                print("✓ Class names validation handled correctly")
                success_count += 1
            else:
                print(f"✗ Unexpected ValueError: {e}")
        except Exception as e:
            print(f"✗ Unexpected error: {e}")
        
        return success_count == 3


def test_api_interface():
    """Test that the API matches the specified interface."""
    print("\n=== Testing API Interface ===")
    
    with tempfile.TemporaryDirectory() as temp_dir:
        # Create dummy model and images
        model_path = os.path.join(temp_dir, "test_model.pth")
        create_dummy_model(model_path)
        image_paths = create_dummy_images(temp_dir, 5)
        
        try:
            # Test the exact interface specified in the task
            clf = ImageClassifier(model_path, device="cpu")
            
            # Test basic interface: clf.predict(list_of_paths, batch_size=32)
            labels = clf.predict(image_paths, batch_size=32)
            
            # Verify return type and content
            assert isinstance(labels, list), "Should return list of labels"
            assert len(labels) == len(image_paths), "Should return one label per image"
            assert all(isinstance(label, str) for label in labels), "Labels should be strings"
            assert all(label in clf.class_names for label in labels), "Labels should be valid class names"
            
            print("✓ API interface matches specification")
            print(f"  Input: {len(image_paths)} image paths, batch_size=32")
            print(f"  Output: {len(labels)} labels")
            print(f"  Classes: {clf.class_names}")
            print(f"  Sample predictions: {labels[:3]}")
            
            return True
            
        except Exception as e:
            print(f"✗ Error in API interface test: {e}")
            return False


def test_device_handling():
    """Test device handling."""
    print("\n=== Testing Device Handling ===")
    
    with tempfile.TemporaryDirectory() as temp_dir:
        model_path = os.path.join(temp_dir, "test_model.pth")
        create_dummy_model(model_path)
        image_paths = create_dummy_images(temp_dir, 2)
        
        success_count = 0
        
        # Test CPU device
        try:
            clf = ImageClassifier(model_path, device="cpu")
            assert clf.device == torch.device("cpu")
            labels = clf.predict(image_paths, batch_size=1)
            print("✓ CPU device handling successful")
            success_count += 1
        except Exception as e:
            print(f"✗ CPU device test failed: {e}")
        
        # Test auto device selection
        try:
            clf = ImageClassifier(model_path, device=None)  # Should auto-select
            labels = clf.predict(image_paths, batch_size=1)
            print(f"✓ Auto device selection successful: {clf.device}")
            success_count += 1
        except Exception as e:
            print(f"✗ Auto device test failed: {e}")
        
        # Test CUDA device (if available)
        if torch.cuda.is_available():
            try:
                clf = ImageClassifier(model_path, device="cuda")
                assert clf.device == torch.device("cuda")
                labels = clf.predict(image_paths, batch_size=1)
                print("✓ CUDA device handling successful")
                success_count += 1
            except Exception as e:
                print(f"✗ CUDA device test failed: {e}")
        else:
            print("⚠ CUDA not available, skipping CUDA test")
            success_count += 1  # Count as success since it's not available
        
        return success_count >= 2


def main():
    """Run all tests."""
    print("ImageClassifier API Tests")
    print("=" * 50)
    
    tests = [
        test_basic_functionality,
        test_convenience_function,
        test_error_handling,
        test_api_interface,
        test_device_handling
    ]
    
    results = []
    for test in tests:
        try:
            result = test()
            results.append(result)
        except Exception as e:
            print(f"✗ Test {test.__name__} crashed: {e}")
            results.append(False)
    
    # Summary
    print("\n" + "=" * 50)
    print("Test Summary:")
    passed = sum(results)
    total = len(results)
    
    test_names = [t.__name__ for t in tests]
    for name, result in zip(test_names, results):
        status = "✓ PASSED" if result else "✗ FAILED"
        print(f"  {name}: {status}")
    
    print(f"\nOverall: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! The ImageClassifier API is working correctly.")
    else:
        print(f"❌ {total - passed} test(s) failed. Please check the implementation.")
    
    return passed == total


if __name__ == "__main__":
    main()
