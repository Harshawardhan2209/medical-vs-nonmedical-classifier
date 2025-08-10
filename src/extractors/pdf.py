"""PDF image extraction using PyMuPDF."""

import os
import tempfile
from typing import List, Tuple, Optional
from pathlib import Path

import fitz  # PyMuPDF
from PIL import Image


class PDFImageExtractor:
    """Extracts images from PDF files using PyMuPDF."""
    
    def __init__(self, temp_dir: Optional[str] = None):
        """Initialize the PDF image extractor.
        
        Args:
            temp_dir: Optional temporary directory to save extracted images.
                     If None, uses system temp directory.
        """
        self.temp_dir = temp_dir or tempfile.gettempdir()
        # Ensure temp directory exists
        os.makedirs(self.temp_dir, exist_ok=True)
    
    def extract_images(self, pdf_path: str) -> List[Tuple[str, int, int]]:
        """Extract all images from a PDF file.
        
        Args:
            pdf_path: Path to the PDF file
            
        Returns:
            List of tuples containing (image_path, page_number, image_index)
            where:
            - image_path: Path to the extracted PNG image
            - page_number: 0-based page number where image was found
            - image_index: 0-based index of image on that page
            
        Raises:
            FileNotFoundError: If PDF file doesn't exist
            Exception: For PDF processing errors
        """
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")
        
        extracted_images = []
        pdf_name = Path(pdf_path).stem
        
        try:
            # Open the PDF document
            doc = fitz.open(pdf_path)
            
            # Iterate through all pages
            for page_num in range(len(doc)):
                page = doc.load_page(page_num)
                
                # Get list of images on the page
                image_list = page.get_images()
                
                # Extract each image
                for img_idx, img in enumerate(image_list):
                    try:
                        # Get the pixmap (image data)
                        xref = img[0]
                        pix = fitz.Pixmap(doc, xref)
                        
                        # Skip if image has alpha channel (CMYK colorspace)
                        if pix.n - pix.alpha < 4:
                            # Convert pixmap to PIL Image
                            img_data = pix.pil_tobytes(format="PNG")
                            pil_image = Image.open(img_data)
                            
                            # Generate filename
                            filename = f"{pdf_name}_page_{page_num:03d}_img_{img_idx:03d}.png"
                            image_path = os.path.join(self.temp_dir, filename)
                            
                            # Save as PNG
                            pil_image.save(image_path, "PNG")
                            
                            extracted_images.append((image_path, page_num, img_idx))
                        
                        # Clean up pixmap
                        pix = None
                        
                    except Exception as e:
                        print(f"Warning: Could not extract image {img_idx} from page {page_num}: {e}")
                        continue
            
            # Close the document
            doc.close()
            
        except Exception as e:
            raise Exception(f"Error processing PDF {pdf_path}: {e}")
        
        return extracted_images
    
    def extract_images_from_page(self, pdf_path: str, page_num: int) -> List[Tuple[str, int, int]]:
        """Extract images from a specific page of a PDF.
        
        Args:
            pdf_path: Path to the PDF file
            page_num: 0-based page number to extract images from
            
        Returns:
            List of tuples containing (image_path, page_number, image_index)
            
        Raises:
            FileNotFoundError: If PDF file doesn't exist
            ValueError: If page number is invalid
            Exception: For PDF processing errors
        """
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")
        
        extracted_images = []
        pdf_name = Path(pdf_path).stem
        
        try:
            # Open the PDF document
            doc = fitz.open(pdf_path)
            
            # Check if page number is valid
            if page_num < 0 or page_num >= len(doc):
                raise ValueError(f"Invalid page number {page_num}. PDF has {len(doc)} pages.")
            
            # Load the specific page
            page = doc.load_page(page_num)
            
            # Get list of images on the page
            image_list = page.get_images()
            
            # Extract each image
            for img_idx, img in enumerate(image_list):
                try:
                    # Get the pixmap (image data)
                    xref = img[0]
                    pix = fitz.Pixmap(doc, xref)
                    
                    # Skip if image has alpha channel (CMYK colorspace)
                    if pix.n - pix.alpha < 4:
                        # Convert pixmap to PIL Image
                        img_data = pix.pil_tobytes(format="PNG")
                        pil_image = Image.open(img_data)
                        
                        # Generate filename
                        filename = f"{pdf_name}_page_{page_num:03d}_img_{img_idx:03d}.png"
                        image_path = os.path.join(self.temp_dir, filename)
                        
                        # Save as PNG
                        pil_image.save(image_path, "PNG")
                        
                        extracted_images.append((image_path, page_num, img_idx))
                    
                    # Clean up pixmap
                    pix = None
                    
                except Exception as e:
                    print(f"Warning: Could not extract image {img_idx} from page {page_num}: {e}")
                    continue
            
            # Close the document
            doc.close()
            
        except Exception as e:
            raise Exception(f"Error processing PDF {pdf_path}: {e}")
        
        return extracted_images
    
    def get_pdf_info(self, pdf_path: str) -> dict:
        """Get basic information about a PDF file.
        
        Args:
            pdf_path: Path to the PDF file
            
        Returns:
            Dictionary with PDF information including page count and total images
            
        Raises:
            FileNotFoundError: If PDF file doesn't exist
        """
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")
        
        try:
            doc = fitz.open(pdf_path)
            page_count = len(doc)
            
            total_images = 0
            for page_num in range(page_count):
                page = doc.load_page(page_num)
                total_images += len(page.get_images())
            
            doc.close()
            
            return {
                "page_count": page_count,
                "total_images": total_images,
                "file_size": os.path.getsize(pdf_path)
            }
            
        except Exception as e:
            raise Exception(f"Error reading PDF info from {pdf_path}: {e}")


def extract_images_from_pdf(pdf_path: str, temp_dir: Optional[str] = None) -> List[Tuple[str, int, int]]:
    """Convenience function to extract images from a PDF file.
    
    Args:
        pdf_path: Path to the PDF file
        temp_dir: Optional temporary directory to save images
        
    Returns:
        List of tuples containing (image_path, page_number, image_index)
    """
    extractor = PDFImageExtractor(temp_dir=temp_dir)
    return extractor.extract_images(pdf_path)
