"""Tests for preprocessing transforms module."""

import unittest
import numpy as np
import torch
from torchvision import transforms
from PIL import Image
import tempfile
import os
import sys
from pathlib import Path

# Add src to path for importing
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from preprocessing.transforms import get_transforms, get_train_transforms, get_val_transforms


class TestPreprocessingTransforms(unittest.TestCase):
    """Test cases for preprocessing transforms."""
    
    def setUp(self):
        """Set up test fixtures."""
        # Create sample images for testing
        self.rgb_image = Image.new('RGB', (300, 200), color=(128, 64, 32))
        self.grayscale_image = Image.new('L', (150, 100), color=128)
        self.rgba_image = Image.new('RGBA', (250, 150), color=(255, 128, 64, 200))
        
    def test_get_transforms_train(self):
        """Test get_transforms function with train=True."""
        transform = get_transforms(train=True)
        
        # Check that it returns a Compose object
        self.assertIsInstance(transform, transforms.Compose)
        
        # Check the transforms in the pipeline
        transform_types = [type(t).__name__ for t in transform.transforms]
        expected_transforms = ['Resize', 'CenterCrop', 'ToTensor', 'Normalize']
        
        self.assertEqual(transform_types, expected_transforms)
        
    def test_get_transforms_val(self):
        """Test get_transforms function with train=False."""
        transform = get_transforms(train=False)
        
        # Check that it returns a Compose object
        self.assertIsInstance(transform, transforms.Compose)
        
        # Should be identical to train transforms (no augmentation implemented yet)
        transform_types = [type(t).__name__ for t in transform.transforms]
        expected_transforms = ['Resize', 'CenterCrop', 'ToTensor', 'Normalize']
        
        self.assertEqual(transform_types, expected_transforms)
    
    def test_get_train_transforms(self):
        """Test convenience function get_train_transforms."""
        transform = get_train_transforms()
        
        self.assertIsInstance(transform, transforms.Compose)
        
        # Should be equivalent to get_transforms(train=True)
        expected_transform = get_transforms(train=True)
        self.assertEqual(len(transform.transforms), len(expected_transform.transforms))
    
    def test_get_val_transforms(self):
        """Test convenience function get_val_transforms."""
        transform = get_val_transforms()
        
        self.assertIsInstance(transform, transforms.Compose)
        
        # Should be equivalent to get_transforms(train=False)
        expected_transform = get_transforms(train=False)
        self.assertEqual(len(transform.transforms), len(expected_transform.transforms))
    
    def test_transform_rgb_image(self):
        """Test applying transform to RGB image."""
        transform = get_transforms()
        
        # Apply transform
        transformed = transform(self.rgb_image)
        
        # Check output is a tensor
        self.assertIsInstance(transformed, torch.Tensor)
        
        # Check tensor shape (3 channels, 224x224)
        self.assertEqual(transformed.shape, (3, 224, 224))
        
        # Check tensor dtype
        self.assertEqual(transformed.dtype, torch.float32)
        
        # Check that values are normalized (should be roughly in range [-2, 2] after normalization)
        self.assertTrue(transformed.min() >= -3.0)
        self.assertTrue(transformed.max() <= 3.0)
    
    def test_transform_grayscale_image(self):
        """Test applying transform to grayscale image."""
        transform = get_transforms()
        
        # Apply transform
        transformed = transform(self.grayscale_image)
        
        # Check output is a tensor
        self.assertIsInstance(transformed, torch.Tensor)
        
        # Should be converted to RGB (3 channels)
        self.assertEqual(transformed.shape, (3, 224, 224))
        
    def test_transform_rgba_image(self):
        """Test applying transform to RGBA image."""
        transform = get_transforms()
        
        # Apply transform
        transformed = transform(self.rgba_image)
        
        # Check output is a tensor
        self.assertIsInstance(transformed, torch.Tensor)
        
        # Should be converted to RGB (3 channels, alpha channel removed)
        self.assertEqual(transformed.shape, (3, 224, 224))
    
    def test_resize_behavior(self):
        """Test that resize transform works correctly."""
        transform = get_transforms()
        
        # Test with different sized images
        large_image = Image.new('RGB', (1000, 800), color='red')
        small_image = Image.new('RGB', (50, 30), color='blue')
        
        transformed_large = transform(large_image)
        transformed_small = transform(small_image)
        
        # Both should result in 224x224
        self.assertEqual(transformed_large.shape, (3, 224, 224))
        self.assertEqual(transformed_small.shape, (3, 224, 224))
    
    def test_normalization_values(self):
        """Test that normalization uses correct ImageNet statistics."""
        transform = get_transforms()
        
        # Find the Normalize transform
        normalize_transform = None
        for t in transform.transforms:
            if isinstance(t, transforms.Normalize):
                normalize_transform = t
                break
        
        self.assertIsNotNone(normalize_transform)
        
        # Check mean and std values (ImageNet statistics)
        expected_mean = [0.485, 0.456, 0.406]
        expected_std = [0.229, 0.224, 0.225]
        
        self.assertEqual(list(normalize_transform.mean), expected_mean)
        self.assertEqual(list(normalize_transform.std), expected_std)
    
    def test_transform_batch_consistency(self):
        """Test that transform produces consistent results for the same image."""
        transform = get_transforms()
        
        # Apply transform multiple times to the same image
        result1 = transform(self.rgb_image)
        result2 = transform(self.rgb_image)
        result3 = transform(self.rgb_image)
        
        # Results should be identical (no random augmentations)
        self.assertTrue(torch.equal(result1, result2))
        self.assertTrue(torch.equal(result2, result3))
    
    def test_center_crop_behavior(self):
        """Test CenterCrop behavior with different aspect ratios."""
        # Create images with different aspect ratios
        wide_image = Image.new('RGB', (400, 200), color='green')  # 2:1 aspect ratio
        tall_image = Image.new('RGB', (200, 400), color='purple')  # 1:2 aspect ratio
        square_image = Image.new('RGB', (300, 300), color='yellow')  # 1:1 aspect ratio
        
        transform = get_transforms()
        
        result_wide = transform(wide_image)
        result_tall = transform(tall_image)
        result_square = transform(square_image)
        
        # All should result in 224x224
        self.assertEqual(result_wide.shape, (3, 224, 224))
        self.assertEqual(result_tall.shape, (3, 224, 224))
        self.assertEqual(result_square.shape, (3, 224, 224))


class TestTransformIntegration(unittest.TestCase):
    """Integration tests for transforms with file I/O."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        
        # Create sample image files
        self.rgb_image = Image.new('RGB', (300, 200), color=(255, 128, 64))
        self.rgb_path = os.path.join(self.temp_dir, 'rgb_test.jpg')
        self.rgb_image.save(self.rgb_path, 'JPEG')
        
        self.png_image = Image.new('RGBA', (250, 150), color=(128, 255, 64, 200))
        self.png_path = os.path.join(self.temp_dir, 'rgba_test.png')
        self.png_image.save(self.png_path, 'PNG')
    
    def tearDown(self):
        """Clean up test fixtures."""
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    def test_load_and_transform_jpeg(self):
        """Test loading and transforming JPEG image."""
        transform = get_transforms()
        
        # Load and transform image
        image = Image.open(self.rgb_path)
        transformed = transform(image)
        
        self.assertIsInstance(transformed, torch.Tensor)
        self.assertEqual(transformed.shape, (3, 224, 224))
    
    def test_load_and_transform_png(self):
        """Test loading and transforming PNG image with alpha channel."""
        transform = get_transforms()
        
        # Load and transform image
        image = Image.open(self.png_path).convert('RGB')  # Convert to RGB as typically done
        transformed = transform(image)
        
        self.assertIsInstance(transformed, torch.Tensor)
        self.assertEqual(transformed.shape, (3, 224, 224))
    
    def test_transforms_preserve_image_data(self):
        """Test that transforms preserve essential image characteristics."""
        transform = get_transforms()
        
        # Create images with distinct colors
        red_image = Image.new('RGB', (224, 224), color=(255, 0, 0))
        blue_image = Image.new('RGB', (224, 224), color=(0, 0, 255))
        
        red_tensor = transform(red_image)
        blue_tensor = transform(blue_image)
        
        # Tensors should be different
        self.assertFalse(torch.equal(red_tensor, blue_tensor))
        
        # Red channel should be higher in red image, blue channel higher in blue image
        # (after normalization, but relative differences should be preserved)
        red_channel_diff = red_tensor[0].mean() - blue_tensor[0].mean()
        blue_channel_diff = blue_tensor[2].mean() - red_tensor[2].mean()
        
        # Red image should have higher values in red channel
        self.assertGreater(red_channel_diff.item(), 0)
        # Blue image should have higher values in blue channel  
        self.assertGreater(blue_channel_diff.item(), 0)


class TestTransformEdgeCases(unittest.TestCase):
    """Test edge cases and error conditions for transforms."""
    
    def test_very_small_image(self):
        """Test transform on very small image."""
        tiny_image = Image.new('RGB', (10, 10), color='red')
        transform = get_transforms()
        
        result = transform(tiny_image)
        
        # Should still result in 224x224
        self.assertEqual(result.shape, (3, 224, 224))
    
    def test_very_large_image(self):
        """Test transform on very large image."""
        # Create a moderately large image (not too large to avoid memory issues)
        large_image = Image.new('RGB', (2000, 1500), color='blue')
        transform = get_transforms()
        
        result = transform(large_image)
        
        # Should still result in 224x224
        self.assertEqual(result.shape, (3, 224, 224))
    
    def test_extreme_aspect_ratios(self):
        """Test transform on images with extreme aspect ratios."""
        # Very wide image
        very_wide = Image.new('RGB', (1000, 50), color='green')
        # Very tall image  
        very_tall = Image.new('RGB', (50, 1000), color='purple')
        
        transform = get_transforms()
        
        result_wide = transform(very_wide)
        result_tall = transform(very_tall)
        
        # Both should result in 224x224
        self.assertEqual(result_wide.shape, (3, 224, 224))
        self.assertEqual(result_tall.shape, (3, 224, 224))


if __name__ == '__main__':
    # Run tests with verbose output
    unittest.main(verbosity=2)
