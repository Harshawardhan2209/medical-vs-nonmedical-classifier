#!/usr/bin/env python3
"""
Medical vs Non-Medical Image Classifier CLI

This CLI script allows users to classify images from PDFs or web URLs as medical or non-medical.
It automatically detects the input type, extracts images, runs inference, and outputs results to JSON.

Usage:
    python medical_classifier.py --input <URL|PDF_PATH> --output results.json
    python medical_classifier.py --input https://example.com --output results.json
    python medical_classifier.py --input document.pdf --output results.json

Requirements:
    - PyMuPDF (for PDF extraction)
    - requests, beautifulsoup4 (for web extraction) 
    - torch, torchvision (for model inference)
    - PIL (for image processing)
"""

import argparse
import json
import os
import tempfile
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Any, Tuple
from urllib.parse import urlparse
import logging

# Add src to Python path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

# Import custom modules
from extractors.pdf import PDFImageExtractor
from extractors.web import WebImageExtractor
from pipeline.infer import ImageClassifier

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)


class MedicalClassifierCLI:
    """CLI wrapper for the medical image classifier."""
    
    def __init__(self, model_path: str = "checkpoints/best_model.pth"):
        """
        Initialize the CLI with model path.
        
        Args:
            model_path: Path to the trained model checkpoint
        """
        self.model_path = Path(model_path)
        self.temp_dir = None
        self.classifier = None
        
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model file not found: {self.model_path}")
    
    def detect_input_type(self, input_str: str) -> str:
        """
        Detect whether input is a URL, PDF, or image file.
        
        Args:
            input_str: Input string (URL or file path)
            
        Returns:
            'url' if input is a web URL, 'pdf' if it's a PDF file, 'image' if it's an image file, 'unknown' otherwise
        """
        # Check if it's a URL
        parsed = urlparse(input_str)
        if parsed.scheme in ('http', 'https'):
            return 'url'
        
        # Check if it's a local file
        if os.path.exists(input_str):
            if input_str.lower().endswith('.pdf'):
                return 'pdf'
            elif input_str.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.gif', '.webp')):
                return 'image'
            else:
                return 'unknown'
        
        return 'unknown'
    
    def extract_images_from_pdf(self, pdf_path: str) -> List[Tuple[str, int, int]]:
        """
        Extract images from a PDF file.
        
        Args:
            pdf_path: Path to PDF file
            
        Returns:
            List of tuples (image_path, page_number, image_index)
        """
        logger.info(f"Extracting images from PDF: {pdf_path}")
        
        # Create temporary directory for extracted images
        self.temp_dir = tempfile.mkdtemp(prefix="medical_classifier_pdf_")
        
        extractor = PDFImageExtractor(temp_dir=self.temp_dir)
        try:
            extracted_images = extractor.extract_images(pdf_path)
            logger.info(f"Extracted {len(extracted_images)} images from PDF")
            return extracted_images
        except Exception as e:
            logger.error(f"Error extracting images from PDF: {e}")
            return []
    
    def extract_images_from_url(self, url: str) -> List[Tuple[str, str]]:
        """
        Extract images from a web URL.
        
        Args:
            url: Web URL to extract images from
            
        Returns:
            List of tuples (local_file_path, original_url)
        """
        logger.info(f"Extracting images from URL: {url}")
        
        # Create temporary directory for downloaded images
        self.temp_dir = tempfile.mkdtemp(prefix="medical_classifier_web_")
        
        extractor = WebImageExtractor()
        try:
            downloaded_images = extractor.extract_images_from_url(url, self.temp_dir)
            logger.info(f"Downloaded {len(downloaded_images)} images from web")
            return downloaded_images
        except Exception as e:
            logger.error(f"Error extracting images from URL: {e}")
            return []
    
    def initialize_classifier(self):
        """Initialize the image classifier."""
        if self.classifier is None:
            logger.info("Loading model...")
            try:
                self.classifier = ImageClassifier(
                    model_path=self.model_path,
                    device=None,  # Let ImageClassifier auto-detect device
                    class_names=['nonmedical', 'medical']
                )
                logger.info("Model loaded successfully")
            except Exception as e:
                logger.error(f"Error loading model: {e}")
                raise
    
    def classify_images(self, image_paths: List[str]) -> Dict[str, Any]:
        """
        Classify a list of images.
        
        Args:
            image_paths: List of image file paths
            
        Returns:
            Dictionary with classification results
        """
        if not image_paths:
            return {"error": "No images to classify"}
        
        logger.info(f"Classifying {len(image_paths)} images...")
        
        self.initialize_classifier()
        
        try:
            results = self.classifier.predict(
                image_paths,
                batch_size=32,
                return_probabilities=True,
                return_confidence=True
            )
            
            logger.info("Classification completed")
            return results
            
        except Exception as e:
            logger.error(f"Error during classification: {e}")
            return {"error": str(e)}
    
    def format_results(self, 
                      classification_results: Dict[str, Any], 
                      input_source: str,
                      input_type: str,
                      extraction_metadata: List[Any] = None) -> Dict[str, Any]:
        """
        Format classification results for JSON output.
        
        Args:
            classification_results: Results from image classification
            input_source: Original input (URL or file path)
            input_type: Type of input ('url' or 'pdf')
            extraction_metadata: Additional metadata from extraction process
            
        Returns:
            Formatted results dictionary
        """
        timestamp = datetime.now().isoformat()
        
        # Handle error case
        if "error" in classification_results:
            return {
                "timestamp": timestamp,
                "input_source": input_source,
                "input_type": input_type,
                "status": "error",
                "error": classification_results["error"],
                "results": []
            }
        
        # Format successful results
        results = []
        labels = classification_results.get('labels', [])
        paths = classification_results.get('paths', [])
        probabilities = classification_results.get('probabilities', [])
        confidences = classification_results.get('confidences', [])
        
        for i in range(len(labels)):
            result_item = {
                "image_path": paths[i] if i < len(paths) else "",
                "prediction": labels[i] if i < len(labels) else "unknown",
                "confidence": float(confidences[i]) if i < len(confidences) else 0.0,
                "probabilities": {
                    "nonmedical": float(probabilities[i][0]) if i < len(probabilities) else 0.0,
                    "medical": float(probabilities[i][1]) if i < len(probabilities) else 0.0
                }
            }
            
            # Add extraction metadata if available
            if extraction_metadata and i < len(extraction_metadata):
                if input_type == 'pdf':
                    # For PDF: metadata is (image_path, page_number, image_index)
                    _, page_num, img_idx = extraction_metadata[i]
                    result_item["source_page"] = page_num
                    result_item["image_index"] = img_idx
                elif input_type == 'url':
                    # For URL: metadata is (local_path, original_url)
                    _, original_url = extraction_metadata[i]
                    result_item["original_url"] = original_url
            
            results.append(result_item)
        
        # Calculate summary statistics
        medical_count = sum(1 for label in labels if label == 'medical')
        nonmedical_count = len(labels) - medical_count
        
        return {
            "timestamp": timestamp,
            "input_source": input_source,
            "input_type": input_type,
            "status": "success",
            "model_path": str(self.model_path),
            "summary": {
                "total_images": len(labels),
                "medical_images": medical_count,
                "nonmedical_images": nonmedical_count,
                "medical_percentage": round((medical_count / len(labels)) * 100, 2) if labels else 0
            },
            "results": results
        }
    
    def cleanup(self):
        """Clean up temporary files."""
        if self.temp_dir and os.path.exists(self.temp_dir):
            try:
                shutil.rmtree(self.temp_dir)
                logger.info(f"Cleaned up temporary directory: {self.temp_dir}")
            except Exception as e:
                logger.warning(f"Failed to clean up temporary directory: {e}")
    
    def process_input(self, input_source: str, output_file: str):
        """
        Process input (URL or PDF) and save results to JSON.
        
        Args:
            input_source: URL or PDF file path
            output_file: Output JSON file path
        """
        try:
            # Detect input type
            input_type = self.detect_input_type(input_source)
            logger.info(f"Detected input type: {input_type}")
            
            if input_type == 'unknown':
                raise ValueError(f"Unsupported input type. Please provide a valid URL, PDF file, or image file.")
            
            # Extract images based on input type
            extraction_metadata = []
            image_paths = []
            
            if input_type == 'pdf':
                extracted_data = self.extract_images_from_pdf(input_source)
                extraction_metadata = extracted_data
                image_paths = [item[0] for item in extracted_data]  # Extract just the image paths
                
            elif input_type == 'url':
                extracted_data = self.extract_images_from_url(input_source)
                extraction_metadata = extracted_data  
                image_paths = [item[0] for item in extracted_data]  # Extract just the image paths
                
            elif input_type == 'image':
                # Single image file - no extraction needed
                logger.info(f"Processing single image file: {input_source}")
                image_paths = [input_source]
                extraction_metadata = []  # No metadata for single images
            
            if not image_paths:
                raise ValueError(f"No images were found in the input: {input_source}")
            
            # Classify images
            classification_results = self.classify_images(image_paths)
            
            # Format results
            formatted_results = self.format_results(
                classification_results, 
                input_source, 
                input_type, 
                extraction_metadata
            )
            
            # Save results to JSON
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(formatted_results, f, indent=2, ensure_ascii=False)
            
            logger.info(f"Results saved to: {output_file}")
            
            # Print summary
            if formatted_results["status"] == "success":
                summary = formatted_results["summary"]
                print(f"\nClassification Summary:")
                print(f"Total images: {summary['total_images']}")
                print(f"Medical images: {summary['medical_images']} ({summary['medical_percentage']}%)")
                print(f"Non-medical images: {summary['nonmedical_images']} ({100 - summary['medical_percentage']:.2f}%)")
                print(f"Results saved to: {output_file}")
            else:
                print(f"Error: {formatted_results.get('error', 'Unknown error')}")
            
        except Exception as e:
            logger.error(f"Error processing input: {e}")
            # Save error results
            error_results = {
                "timestamp": datetime.now().isoformat(),
                "input_source": input_source,
                "input_type": input_type if 'input_type' in locals() else 'unknown',
                "status": "error",
                "error": str(e),
                "results": []
            }
            
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(error_results, f, indent=2, ensure_ascii=False)
            
            print(f"Error occurred. Details saved to: {output_file}")
            sys.exit(1)
            
        finally:
            # Clean up temporary files
            self.cleanup()


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Medical vs Non-Medical Image Classifier CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python medical_classifier.py --input https://example.com/medical-page --output results.json
  python medical_classifier.py --input document.pdf --output results.json
  python medical_classifier.py --input image.jpg --output results.json
  python medical_classifier.py --input /path/to/document.pdf --output /path/to/results.json
        """
    )
    
    parser.add_argument(
        '--input', '-i',
        required=True,
        help='Input source: URL, PDF file path, or image file path'
    )
    
    parser.add_argument(
        '--output', '-o', 
        required=True,
        help='Output JSON file path'
    )
    
    parser.add_argument(
        '--model', '-m',
        default='checkpoints/best_model.pth',
        help='Path to model checkpoint (default: checkpoints/best_model.pth)'
    )
    
    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help='Enable verbose logging'
    )
    
    args = parser.parse_args()
    
    # Set logging level
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    # Validate output directory exists
    output_dir = os.path.dirname(os.path.abspath(args.output))
    if not os.path.exists(output_dir):
        logger.error(f"Output directory does not exist: {output_dir}")
        sys.exit(1)
    
    # Create CLI instance and process input
    try:
        cli = MedicalClassifierCLI(model_path=args.model)
        cli.process_input(args.input, args.output)
    except Exception as e:
        logger.error(f"Failed to initialize CLI: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
