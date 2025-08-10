"""Tests for image extraction modules."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock

import pytest
from PIL import Image

# Add src to path for importing
import sys
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from extractors.pdf import PDFImageExtractor, extract_images_from_pdf
from extractors.web import WebImageExtractor, extract_images_from_website


class TestPDFImageExtractor(unittest.TestCase):
    """Test cases for PDFImageExtractor."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        self.extractor = PDFImageExtractor(temp_dir=self.temp_dir)
        
    def tearDown(self):
        """Clean up test fixtures."""
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    def test_init_with_temp_dir(self):
        """Test initialization with custom temp directory."""
        extractor = PDFImageExtractor(temp_dir=self.temp_dir)
        self.assertEqual(extractor.temp_dir, self.temp_dir)
        self.assertTrue(os.path.exists(self.temp_dir))
    
    def test_init_without_temp_dir(self):
        """Test initialization without temp directory uses system default."""
        extractor = PDFImageExtractor()
        self.assertIsNotNone(extractor.temp_dir)
        self.assertTrue(os.path.exists(extractor.temp_dir))
    
    def test_extract_images_file_not_found(self):
        """Test extract_images raises FileNotFoundError for non-existent PDF."""
        with self.assertRaises(FileNotFoundError):
            self.extractor.extract_images("nonexistent.pdf")
    
    def test_get_pdf_info_file_not_found(self):
        """Test get_pdf_info raises FileNotFoundError for non-existent PDF."""
        with self.assertRaises(FileNotFoundError):
            self.extractor.get_pdf_info("nonexistent.pdf")
    
    @patch('extractors.pdf.fitz.open')
    def test_extract_images_success(self, mock_fitz_open):
        """Test successful image extraction from PDF."""
        # Mock PDF document
        mock_doc = Mock()
        mock_doc.__len__.return_value = 1  # 1 page
        
        # Mock page
        mock_page = Mock()
        mock_page.get_images.return_value = [(123, 0, 100, 100, 8, 'DeviceRGB', '', 'DCTDecode', '')]
        mock_doc.load_page.return_value = mock_page
        
        # Mock pixmap
        mock_pixmap = Mock()
        mock_pixmap.n = 3  # RGB
        mock_pixmap.alpha = 0
        mock_pixmap.pil_tobytes.return_value = b'\x89PNG\r\n\x1a\n...'  # Mock PNG data
        
        mock_fitz_open.return_value = mock_doc
        
        # Create a test PDF file (empty, just for file existence check)
        test_pdf_path = os.path.join(self.temp_dir, "test.pdf")
        with open(test_pdf_path, 'wb') as f:
            f.write(b'%PDF-1.4\n%mock pdf data')
        
        with patch('extractors.pdf.fitz.Pixmap', return_value=mock_pixmap), \
             patch('extractors.pdf.Image.open') as mock_image_open, \
             patch('extractors.pdf.Image.open.return_value.save') as mock_save:
            
            mock_pil_image = Mock()
            mock_image_open.return_value = mock_pil_image
            
            result = self.extractor.extract_images(test_pdf_path)
            
            self.assertIsInstance(result, list)
            mock_doc.load_page.assert_called_with(0)
            mock_page.get_images.assert_called_once()
    
    @patch('extractors.pdf.fitz.open')
    def test_get_pdf_info_success(self, mock_fitz_open):
        """Test successful PDF info retrieval."""
        # Mock PDF document
        mock_doc = Mock()
        mock_doc.__len__.return_value = 2  # 2 pages
        
        # Mock pages
        mock_page1 = Mock()
        mock_page1.get_images.return_value = [Mock(), Mock()]  # 2 images
        mock_page2 = Mock()
        mock_page2.get_images.return_value = [Mock()]  # 1 image
        
        mock_doc.load_page.side_effect = [mock_page1, mock_page2]
        mock_fitz_open.return_value = mock_doc
        
        # Create a test PDF file
        test_pdf_path = os.path.join(self.temp_dir, "test.pdf")
        with open(test_pdf_path, 'wb') as f:
            f.write(b'%PDF-1.4\n%mock pdf data')
        
        result = self.extractor.get_pdf_info(test_pdf_path)
        
        self.assertEqual(result['page_count'], 2)
        self.assertEqual(result['total_images'], 3)
        self.assertIn('file_size', result)
    
    def test_convenience_function(self):
        """Test convenience function extract_images_from_pdf."""
        test_pdf_path = os.path.join(self.temp_dir, "test.pdf")
        with open(test_pdf_path, 'wb') as f:
            f.write(b'%PDF-1.4\n%mock pdf data')
        
        with patch.object(PDFImageExtractor, 'extract_images', return_value=[]) as mock_extract:
            result = extract_images_from_pdf(test_pdf_path, self.temp_dir)
            mock_extract.assert_called_once_with(test_pdf_path)
            self.assertIsInstance(result, list)


class TestWebImageExtractor(unittest.TestCase):
    """Test cases for WebImageExtractor."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        self.extractor = WebImageExtractor(timeout=5, max_file_size=1024*1024)
    
    def tearDown(self):
        """Clean up test fixtures."""
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    def test_init(self):
        """Test WebImageExtractor initialization."""
        extractor = WebImageExtractor(timeout=10, max_file_size=5*1024*1024)
        self.assertEqual(extractor.timeout, 10)
        self.assertEqual(extractor.max_file_size, 5*1024*1024)
        self.assertIsNotNone(extractor.session)
    
    def test_is_likely_image_url(self):
        """Test URL image type detection."""
        # Should return True for image extensions
        self.assertTrue(self.extractor._is_likely_image_url("https://example.com/image.jpg"))
        self.assertTrue(self.extractor._is_likely_image_url("https://example.com/image.png"))
        self.assertTrue(self.extractor._is_likely_image_url("https://example.com/image.gif"))
        
        # Should return True even without extensions (dynamic URLs)
        self.assertTrue(self.extractor._is_likely_image_url("https://example.com/dynamic"))
    
    def test_filter_duplicates(self):
        """Test duplicate URL filtering."""
        urls = [
            "https://example.com/img1.jpg",
            "https://example.com/img2.jpg", 
            "https://example.com/img1.jpg",  # duplicate
            "https://example.com/img3.jpg",
            "https://example.com/img2.jpg"   # duplicate
        ]
        
        unique_urls = self.extractor._filter_duplicates(urls)
        
        self.assertEqual(len(unique_urls), 3)
        self.assertEqual(unique_urls, [
            "https://example.com/img1.jpg",
            "https://example.com/img2.jpg",
            "https://example.com/img3.jpg"
        ])
    
    def test_get_file_extension_from_url(self):
        """Test file extension detection from URL."""
        self.assertEqual(self.extractor._get_file_extension("https://example.com/image.jpg", ""), ".jpg")
        self.assertEqual(self.extractor._get_file_extension("https://example.com/image.png", ""), ".png")
        self.assertEqual(self.extractor._get_file_extension("https://example.com/image.jpeg", ""), ".jpeg")
    
    def test_get_file_extension_from_content_type(self):
        """Test file extension detection from content type."""
        self.assertEqual(self.extractor._get_file_extension("https://example.com/dynamic", "image/jpeg"), ".jpg")
        self.assertEqual(self.extractor._get_file_extension("https://example.com/dynamic", "image/png"), ".png")
        self.assertEqual(self.extractor._get_file_extension("https://example.com/dynamic", "image/gif"), ".gif")
        self.assertEqual(self.extractor._get_file_extension("https://example.com/dynamic", "unknown"), ".jpg")  # default
    
    @patch('extractors.web.BeautifulSoup')
    @patch('extractors.web.requests.Session.get')
    def test_extract_image_urls(self, mock_get, mock_bs):
        """Test image URL extraction from HTML."""
        # Mock HTML response
        mock_response = Mock()
        mock_response.content = b'<html>mock content</html>'
        mock_get.return_value = mock_response
        
        # Mock BeautifulSoup and img tags
        mock_soup = Mock()
        mock_img1 = Mock()
        mock_img1.get.side_effect = lambda attr, default=None: {
            'src': 'image1.jpg',
            'data-src': None,
            'data-lazy-src': None
        }.get(attr, default)
        
        mock_img2 = Mock()
        mock_img2.get.side_effect = lambda attr, default=None: {
            'src': None,
            'data-src': 'image2.png',
            'data-lazy-src': None
        }.get(attr, default)
        
        mock_soup.find_all.return_value = [mock_img1, mock_img2]
        mock_bs.return_value = mock_soup
        
        base_url = "https://example.com"
        img_tags = mock_soup.find_all.return_value
        
        urls = self.extractor._extract_image_urls(img_tags, base_url)
        
        expected_urls = [
            "https://example.com/image1.jpg",
            "https://example.com/image2.png"
        ]
        self.assertEqual(urls, expected_urls)
    
    @patch('extractors.web.requests.Session.get')
    @patch('extractors.web.requests.Session.head')
    def test_extract_images_from_url_request_error(self, mock_head, mock_get):
        """Test handling of request errors during URL fetching."""
        import requests
        mock_get.side_effect = requests.RequestException("Connection error")
        
        result = self.extractor.extract_images_from_url("https://example.com", self.temp_dir)
        
        self.assertEqual(result, [])
        mock_get.assert_called_once()
    
    def test_convenience_function(self):
        """Test convenience function extract_images_from_website."""
        with patch.object(WebImageExtractor, 'extract_images_from_url', return_value=[]) as mock_extract:
            result = extract_images_from_website("https://example.com", self.temp_dir)
            mock_extract.assert_called_once_with("https://example.com", self.temp_dir)
            self.assertIsInstance(result, list)


class TestExtractorIntegration(unittest.TestCase):
    """Integration tests for extractors."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
    
    def tearDown(self):
        """Clean up test fixtures."""
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    def test_create_sample_image(self):
        """Test creating and validating a sample image."""
        # Create a sample PNG image
        img = Image.new('RGB', (100, 100), color='red')
        img_path = os.path.join(self.temp_dir, 'test_image.png')
        img.save(img_path, 'PNG')
        
        self.assertTrue(os.path.exists(img_path))
        
        # Verify image can be opened
        with Image.open(img_path) as loaded_img:
            self.assertEqual(loaded_img.size, (100, 100))
            self.assertEqual(loaded_img.mode, 'RGB')


if __name__ == '__main__':
    # Run tests with verbose output
    unittest.main(verbosity=2)
