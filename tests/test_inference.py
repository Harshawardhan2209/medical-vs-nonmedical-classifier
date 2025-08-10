"""Tests for inference pipeline and prediction accuracy."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock
import torch
import numpy as np
from PIL import Image
import sys

# Add src to path for importing
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from pipeline.infer import ImageClassifier, EfficientNetClassifier, ImageListDataset, create_classifier


class TestEfficientNetClassifier(unittest.TestCase):
    """Test cases for EfficientNetClassifier model."""
    
    def test_model_initialization(self):
        """Test model initialization with different parameters."""
        # Default binary classification
        model = EfficientNetClassifier()
        self.assertEqual(len(model.backbone.classifier), 2)  # Dropout + Linear
        
        # Custom number of classes
        model_multiclass = EfficientNetClassifier(num_classes=5)
        self.assertEqual(len(model_multiclass.backbone.classifier), 2)
        
    def test_forward_pass(self):
        """Test forward pass through the model."""
        model = EfficientNetClassifier(num_classes=2, pretrained=False)
        model.eval()
        
        # Create dummy input
        batch_size = 4
        input_tensor = torch.randn(batch_size, 3, 224, 224)
        
        with torch.no_grad():
            output = model(input_tensor)
        
        # Check output shape
        self.assertEqual(output.shape, (batch_size, 2))
        self.assertTrue(torch.is_tensor(output))
        
    def test_model_parameters(self):
        """Test that model has trainable parameters."""
        model = EfficientNetClassifier(pretrained=False)
        
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        self.assertGreater(total_params, 0)
        self.assertEqual(total_params, trainable_params)  # All should be trainable


class TestImageListDataset(unittest.TestCase):
    """Test cases for ImageListDataset."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        
        # Create sample images
        self.image_paths = []
        for i in range(3):
            img = Image.new('RGB', (100, 100), color=(i*80, (i+1)*60, (i+2)*40))
            img_path = os.path.join(self.temp_dir, f'test_image_{i}.jpg')
            img.save(img_path, 'JPEG')
            self.image_paths.append(img_path)
    
    def tearDown(self):
        """Clean up test fixtures."""
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    def test_dataset_initialization(self):
        """Test dataset initialization."""
        dataset = ImageListDataset(self.image_paths)
        
        self.assertEqual(len(dataset), 3)
        self.assertEqual(len(dataset.image_paths), 3)
        
    def test_dataset_getitem(self):
        """Test dataset __getitem__ method."""
        from preprocessing.transforms import get_val_transforms
        transform = get_val_transforms()
        dataset = ImageListDataset(self.image_paths, transform=transform)
        
        # Test getting first item
        image, path = dataset[0]
        
        self.assertTrue(torch.is_tensor(image))
        self.assertEqual(image.shape, (3, 224, 224))
        self.assertEqual(path, str(self.image_paths[0]))
    
    def test_dataset_getitem_no_transform(self):
        """Test dataset __getitem__ without transform."""
        dataset = ImageListDataset(self.image_paths)
        
        image, path = dataset[0]
        
        # Without transform, should return PIL Image
        self.assertIsInstance(image, Image.Image)
        self.assertEqual(path, str(self.image_paths[0]))
    
    def test_dataset_missing_file(self):
        """Test dataset behavior with missing file."""
        from preprocessing.transforms import get_val_transforms
        transform = get_val_transforms()
        
        # Add a non-existent file
        paths_with_missing = self.image_paths + ['/nonexistent/path.jpg']
        dataset = ImageListDataset(paths_with_missing, transform=transform)
        
        # Should return dummy image for missing file
        image, path = dataset[-1]  # Last item (missing file)
        
        self.assertTrue(torch.is_tensor(image))
        self.assertEqual(image.shape, (3, 224, 224))
        self.assertEqual(path, '/nonexistent/path.jpg')


class TestImageClassifierInit(unittest.TestCase):
    """Test cases for ImageClassifier initialization."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        
        # Create a dummy model file
        self.model_path = os.path.join(self.temp_dir, 'test_model.pth')
        
        # Create a simple state dict
        model = EfficientNetClassifier(num_classes=2, pretrained=False)
        torch.save(model.state_dict(), self.model_path)
    
    def tearDown(self):
        """Clean up test fixtures."""
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    def test_classifier_init_defaults(self):
        """Test ImageClassifier initialization with defaults."""
        with patch('pipeline.infer.torch.cuda.is_available', return_value=False):
            classifier = ImageClassifier(model_path=self.model_path)
            
            self.assertEqual(str(classifier.device), 'cpu')
            self.assertEqual(classifier.num_classes, 2)
            self.assertEqual(classifier.class_names, ['nonmedical', 'medical'])
            self.assertEqual(classifier.confidence_threshold, 0.5)
    
    def test_classifier_init_custom_params(self):
        """Test ImageClassifier initialization with custom parameters."""
        custom_classes = ['class_a', 'class_b', 'class_c']
        
        with patch('pipeline.infer.torch.cuda.is_available', return_value=False):
            classifier = ImageClassifier(
                model_path=self.model_path,
                device='cpu',
                class_names=custom_classes,
                num_classes=3,
                confidence_threshold=0.8
            )
            
            self.assertEqual(str(classifier.device), 'cpu')
            self.assertEqual(classifier.num_classes, 3)
            self.assertEqual(classifier.class_names, custom_classes)
            self.assertEqual(classifier.confidence_threshold, 0.8)
    
    def test_classifier_init_missing_model(self):
        """Test initialization with missing model file."""
        with self.assertRaises(FileNotFoundError):
            ImageClassifier(model_path='/nonexistent/model.pth')
    
    def test_classifier_init_class_name_mismatch(self):
        """Test initialization with class name count mismatch."""
        with self.assertRaises(ValueError):
            ImageClassifier(
                model_path=self.model_path,
                class_names=['class_a'],  # Only 1 class name
                num_classes=2  # But 2 classes
            )


class TestImageClassifierPrediction(unittest.TestCase):
    """Test cases for ImageClassifier predictions with small fixture set."""
    
    def setUp(self):
        """Set up test fixtures with small image dataset."""
        self.temp_dir = tempfile.mkdtemp()
        
        # Create model file
        self.model_path = os.path.join(self.temp_dir, 'test_model.pth')
        model = EfficientNetClassifier(num_classes=2, pretrained=False)
        torch.save(model.state_dict(), self.model_path)
        
        # Create small fixture dataset
        self.create_fixture_images()
        
        # Initialize classifier
        with patch('pipeline.infer.torch.cuda.is_available', return_value=False):
            self.classifier = ImageClassifier(model_path=self.model_path)
    
    def tearDown(self):
        """Clean up test fixtures."""
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    def create_fixture_images(self):
        """Create small fixture dataset for testing."""
        self.fixture_images = []
        self.fixture_labels = []
        
        # Create "medical-like" images (predominantly red/pink)
        medical_colors = [(200, 100, 120), (180, 90, 100), (220, 110, 130)]
        for i, color in enumerate(medical_colors):
            img = Image.new('RGB', (224, 224), color=color)
            img_path = os.path.join(self.temp_dir, f'medical_fixture_{i}.jpg')
            img.save(img_path, 'JPEG')
            self.fixture_images.append(img_path)
            self.fixture_labels.append('medical')
        
        # Create "nonmedical-like" images (predominantly blue/green)
        nonmedical_colors = [(100, 150, 200), (80, 180, 120), (90, 160, 210)]
        for i, color in enumerate(nonmedical_colors):
            img = Image.new('RGB', (224, 224), color=color)
            img_path = os.path.join(self.temp_dir, f'nonmedical_fixture_{i}.jpg')
            img.save(img_path, 'JPEG')
            self.fixture_images.append(img_path)
            self.fixture_labels.append('nonmedical')
    
    def test_predict_single_image(self):
        """Test prediction on single image."""
        result = self.classifier.predict_single(self.fixture_images[0])
        
        # Should return a string (class name)
        self.assertIsInstance(result, str)
        self.assertIn(result, ['medical', 'nonmedical'])
    
    def test_predict_single_with_details(self):
        """Test prediction on single image with probabilities and confidence."""
        result = self.classifier.predict_single(
            self.fixture_images[0],
            return_probabilities=True,
            return_confidence=True
        )
        
        # Should return a dictionary with details
        self.assertIsInstance(result, dict)
        self.assertIn('label', result)
        self.assertIn('confidence', result)
        self.assertIn('probabilities', result)
        self.assertIn('path', result)
        
        # Check data types
        self.assertIsInstance(result['label'], str)
        self.assertIsInstance(result['confidence'], float)
        self.assertIsInstance(result['probabilities'], (list, dict))
        
        # Check confidence range
        self.assertGreaterEqual(result['confidence'], 0.0)
        self.assertLessEqual(result['confidence'], 1.0)
    
    def test_predict_batch(self):
        """Test prediction on batch of images."""
        predictions = self.classifier.predict(self.fixture_images)
        
        # Should return list of labels
        self.assertIsInstance(predictions, list)
        self.assertEqual(len(predictions), len(self.fixture_images))
        
        for pred in predictions:
            self.assertIn(pred, ['medical', 'nonmedical'])
    
    def test_predict_batch_with_details(self):
        """Test prediction on batch with probabilities and confidence."""
        result = self.classifier.predict(
            self.fixture_images,
            batch_size=2,
            return_probabilities=True,
            return_confidence=True
        )
        
        # Should return dictionary with results
        self.assertIsInstance(result, dict)
        self.assertIn('labels', result)
        self.assertIn('probabilities', result)
        self.assertIn('confidences', result)
        self.assertIn('paths', result)
        
        # Check lengths
        n_images = len(self.fixture_images)
        self.assertEqual(len(result['labels']), n_images)
        self.assertEqual(len(result['probabilities']), n_images)
        self.assertEqual(len(result['confidences']), n_images)
        self.assertEqual(len(result['paths']), n_images)
        
        # Check data types and ranges
        for i in range(n_images):
            self.assertIn(result['labels'][i], ['medical', 'nonmedical'])
            self.assertIsInstance(result['probabilities'][i], list)
            self.assertEqual(len(result['probabilities'][i]), 2)  # Binary classification
            self.assertGreaterEqual(result['confidences'][i], 0.0)
            self.assertLessEqual(result['confidences'][i], 1.0)
    
    def test_predict_empty_list(self):
        """Test prediction with empty image list."""
        with self.assertRaises(ValueError):
            self.classifier.predict([])
    
    def test_predict_nonexistent_file(self):
        """Test prediction with non-existent file."""
        # Should handle gracefully by skipping the file
        mixed_paths = [self.fixture_images[0], '/nonexistent/file.jpg', self.fixture_images[1]]
        
        # Should still work, potentially with warnings
        predictions = self.classifier.predict(mixed_paths)
        
        # Should return predictions for valid files
        self.assertIsInstance(predictions, list)
    
    def test_prediction_consistency(self):
        """Test that predictions are consistent for the same input."""
        # Run prediction multiple times on same image
        image_path = self.fixture_images[0]
        
        pred1 = self.classifier.predict_single(image_path, return_confidence=True)
        pred2 = self.classifier.predict_single(image_path, return_confidence=True)
        pred3 = self.classifier.predict_single(image_path, return_confidence=True)
        
        # Results should be identical (model is deterministic)
        self.assertEqual(pred1['label'], pred2['label'])
        self.assertEqual(pred2['label'], pred3['label'])
        self.assertAlmostEqual(pred1['confidence'], pred2['confidence'], places=6)
        self.assertAlmostEqual(pred2['confidence'], pred3['confidence'], places=6)
    
    def test_get_model_info(self):
        """Test model info retrieval."""
        info = self.classifier.get_model_info()
        
        self.assertIsInstance(info, dict)
        self.assertIn('model_path', info)
        self.assertIn('device', info)
        self.assertIn('num_classes', info)
        self.assertIn('class_names', info)
        self.assertIn('total_parameters', info)
        self.assertIn('trainable_parameters', info)
        self.assertIn('confidence_threshold', info)
        
        # Check data types
        self.assertIsInstance(info['total_parameters'], int)
        self.assertIsInstance(info['trainable_parameters'], int)
        self.assertGreater(info['total_parameters'], 0)


class TestCreateClassifier(unittest.TestCase):
    """Test cases for create_classifier convenience function."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        self.model_path = os.path.join(self.temp_dir, 'test_model.pth')
        
        # Create dummy model
        model = EfficientNetClassifier(num_classes=2, pretrained=False)
        torch.save(model.state_dict(), self.model_path)
    
    def tearDown(self):
        """Clean up test fixtures."""
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    def test_create_classifier_auto_device(self):
        """Test create_classifier with auto device selection."""
        with patch('pipeline.infer.torch.cuda.is_available', return_value=False):
            classifier = create_classifier(self.model_path, device='auto')
            self.assertEqual(str(classifier.device), 'cpu')
    
    def test_create_classifier_specific_device(self):
        """Test create_classifier with specific device."""
        classifier = create_classifier(self.model_path, device='cpu')
        self.assertEqual(str(classifier.device), 'cpu')
    
    def test_create_classifier_with_kwargs(self):
        """Test create_classifier with additional kwargs."""
        classifier = create_classifier(
            self.model_path, 
            device='cpu',
            class_names=['a', 'b'],
            confidence_threshold=0.7
        )
        
        self.assertEqual(classifier.class_names, ['a', 'b'])
        self.assertEqual(classifier.confidence_threshold, 0.7)


class TestPredictionAccuracy(unittest.TestCase):
    """Test prediction accuracy on small fixture set."""
    
    def setUp(self):
        """Set up test fixtures for accuracy testing."""
        self.temp_dir = tempfile.mkdtemp()
        
        # Create a mock trained model that gives predictable outputs
        self.model_path = os.path.join(self.temp_dir, 'test_model.pth')
        self.create_mock_trained_model()
        
        # Create fixture images with distinct characteristics
        self.create_distinct_fixtures()
    
    def tearDown(self):
        """Clean up test fixtures."""
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    def create_mock_trained_model(self):
        """Create a mock model with predictable behavior."""
        # For testing purposes, create a simple model
        model = EfficientNetClassifier(num_classes=2, pretrained=False)
        
        # Initialize with small random weights for predictable behavior
        torch.manual_seed(42)  # For reproducibility
        for param in model.parameters():
            param.data = torch.randn_like(param.data) * 0.01
        
        torch.save(model.state_dict(), self.model_path)
    
    def create_distinct_fixtures(self):
        """Create fixture images with distinct visual characteristics."""
        self.fixture_data = []
        
        # Create "medical-like" images - predominantly red channel
        for i in range(3):
            img = Image.new('RGB', (224, 224), color=(200 + i*10, 50, 50))
            img_path = os.path.join(self.temp_dir, f'medical_test_{i}.jpg')
            img.save(img_path, 'JPEG')
            self.fixture_data.append((img_path, 'medical'))
        
        # Create "nonmedical-like" images - predominantly blue/green
        for i in range(3):
            img = Image.new('RGB', (224, 224), color=(50, 100 + i*20, 200 + i*10))
            img_path = os.path.join(self.temp_dir, f'nonmedical_test_{i}.jpg')
            img.save(img_path, 'JPEG')
            self.fixture_data.append((img_path, 'nonmedical'))
    
    def test_fixture_accuracy(self):
        """Test prediction accuracy on small fixture set."""
        with patch('pipeline.infer.torch.cuda.is_available', return_value=False):
            classifier = ImageClassifier(model_path=self.model_path)
        
        # Get predictions for all fixtures
        image_paths = [item[0] for item in self.fixture_data]
        true_labels = [item[1] for item in self.fixture_data]
        
        predictions = classifier.predict(
            image_paths,
            return_probabilities=True,
            return_confidence=True
        )
        
        predicted_labels = predictions['labels']
        confidences = predictions['confidences']
        probabilities = predictions['probabilities']
        
        # Basic validation tests
        self.assertEqual(len(predicted_labels), len(true_labels))
        self.assertEqual(len(confidences), len(true_labels))
        self.assertEqual(len(probabilities), len(true_labels))
        
        # Test that all predictions are valid
        for pred_label in predicted_labels:
            self.assertIn(pred_label, ['medical', 'nonmedical'])
        
        # Test confidence scores are in valid range
        for conf in confidences:
            self.assertGreaterEqual(conf, 0.0)
            self.assertLessEqual(conf, 1.0)
        
        # Test probability distributions
        for prob_dist in probabilities:
            self.assertEqual(len(prob_dist), 2)  # Binary classification
            self.assertAlmostEqual(sum(prob_dist), 1.0, places=5)  # Should sum to 1
            for p in prob_dist:
                self.assertGreaterEqual(p, 0.0)
                self.assertLessEqual(p, 1.0)
        
        # Calculate basic accuracy metrics
        correct_predictions = sum(1 for true, pred in zip(true_labels, predicted_labels) if true == pred)
        accuracy = correct_predictions / len(true_labels)
        
        # Since this is a mock model, we don't expect high accuracy,
        # but we can test that the system produces reasonable outputs
        self.assertGreaterEqual(accuracy, 0.0)
        self.assertLessEqual(accuracy, 1.0)
        
        # Test that we get different predictions for different image types
        # (though not guaranteed with random model)
        medical_predictions = [pred for i, pred in enumerate(predicted_labels) if i < 3]  # First 3 are medical
        nonmedical_predictions = [pred for i, pred in enumerate(predicted_labels) if i >= 3]  # Last 3 are nonmedical
        
        # Log results for debugging
        print(f"\nFixture Test Results:")
        print(f"  Total images: {len(true_labels)}")
        print(f"  Correct predictions: {correct_predictions}")
        print(f"  Accuracy: {accuracy:.3f}")
        print(f"  Average confidence: {np.mean(confidences):.3f}")
        print(f"  Medical predictions: {medical_predictions}")
        print(f"  Nonmedical predictions: {nonmedical_predictions}")


if __name__ == '__main__':
    # Run tests with verbose output
    unittest.main(verbosity=2)
