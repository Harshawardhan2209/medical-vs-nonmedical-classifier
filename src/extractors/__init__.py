"""Feature extraction modules."""

from .web import WebImageExtractor, extract_images_from_website
from .pdf import PDFImageExtractor, extract_images_from_pdf

__all__ = [
    'WebImageExtractor', 'extract_images_from_website',
    'PDFImageExtractor', 'extract_images_from_pdf'
]
