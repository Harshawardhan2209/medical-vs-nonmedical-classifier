"""
Web image extractor module.

This module provides functionality to extract images from web pages by:
1. Fetching HTML content via requests
2. Parsing with BeautifulSoup to find image elements
3. Resolving relative URLs to absolute URLs
4. Filtering out duplicates
5. Downloading images to a temporary directory
6. Returning list of local paths and original URLs
"""

import os
import tempfile
import logging
from urllib.parse import urljoin, urlparse
from typing import List, Tuple, Set
import requests
from bs4 import BeautifulSoup
from PIL import Image
import hashlib

# Set up logging
logger = logging.getLogger(__name__)


class WebImageExtractor:
    """Extracts images from web pages."""
    
    def __init__(self, timeout: int = 10, max_file_size: int = 10 * 1024 * 1024):
        """
        Initialize the web image extractor.
        
        Args:
            timeout: Request timeout in seconds
            max_file_size: Maximum file size to download in bytes (default: 10MB)
        """
        self.timeout = timeout
        self.max_file_size = max_file_size
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        })
        
    def extract_images_from_url(self, url: str, temp_dir: str = None) -> List[Tuple[str, str]]:
        """
        Extract images from a web page URL.
        
        Args:
            url: URL of the web page to extract images from
            temp_dir: Directory to save downloaded images (if None, creates temp dir)
            
        Returns:
            List of tuples containing (local_file_path, original_url)
        """
        if temp_dir is None:
            temp_dir = tempfile.mkdtemp(prefix="web_images_")
        
        try:
            # Fetch HTML content
            logger.info(f"Fetching HTML content from: {url}")
            response = self.session.get(url, timeout=self.timeout)
            response.raise_for_status()
            
            # Parse HTML with BeautifulSoup
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Find all image elements
            img_tags = soup.find_all('img')
            logger.info(f"Found {len(img_tags)} image tags")
            
            # Extract image URLs
            image_urls = self._extract_image_urls(img_tags, url)
            
            # Filter duplicates
            unique_urls = self._filter_duplicates(image_urls)
            logger.info(f"Found {len(unique_urls)} unique image URLs")
            
            # Download images
            downloaded_images = self._download_images(unique_urls, temp_dir)
            
            return downloaded_images
            
        except requests.RequestException as e:
            logger.error(f"Error fetching URL {url}: {str(e)}")
            return []
        except Exception as e:
            logger.error(f"Unexpected error processing URL {url}: {str(e)}")
            return []
    
    def _extract_image_urls(self, img_tags: List, base_url: str) -> List[str]:
        """
        Extract and resolve image URLs from img tags.
        
        Args:
            img_tags: List of BeautifulSoup img tag elements
            base_url: Base URL for resolving relative URLs
            
        Returns:
            List of absolute image URLs
        """
        image_urls = []
        
        for img in img_tags:
            # Try different attributes that might contain image URLs
            src = img.get('src') or img.get('data-src') or img.get('data-lazy-src')
            
            if src:
                # Resolve relative URLs
                absolute_url = urljoin(base_url, src)
                
                # Basic validation - check if it looks like an image URL
                if self._is_likely_image_url(absolute_url):
                    image_urls.append(absolute_url)
        
        return image_urls
    
    def _is_likely_image_url(self, url: str) -> bool:
        """
        Check if URL is likely to be an image based on extension or content type indicators.
        
        Args:
            url: URL to check
            
        Returns:
            True if URL is likely an image, False otherwise
        """
        # Common image file extensions
        image_extensions = {'.jpg', '.jpeg', '.png', '.gif', '.bmp', '.webp', '.svg', '.tiff', '.ico'}
        
        # Parse URL to get path
        parsed = urlparse(url)
        path = parsed.path.lower()
        
        # Check if URL ends with image extension
        for ext in image_extensions:
            if path.endswith(ext):
                return True
        
        # Also accept URLs that might be images but don't have extensions
        # (e.g., dynamic image URLs)
        return True
    
    def _filter_duplicates(self, urls: List[str]) -> List[str]:
        """
        Filter out duplicate URLs.
        
        Args:
            urls: List of URLs
            
        Returns:
            List of unique URLs
        """
        seen: Set[str] = set()
        unique_urls = []
        
        for url in urls:
            if url not in seen:
                seen.add(url)
                unique_urls.append(url)
        
        return unique_urls
    
    def _download_images(self, urls: List[str], temp_dir: str) -> List[Tuple[str, str]]:
        """
        Download images from URLs to temporary directory.
        
        Args:
            urls: List of image URLs to download
            temp_dir: Directory to save images
            
        Returns:
            List of tuples containing (local_file_path, original_url)
        """
        downloaded_images = []
        
        for i, url in enumerate(urls):
            try:
                logger.debug(f"Downloading image {i+1}/{len(urls)}: {url}")
                
                # Head request to check content type and size
                head_response = self.session.head(url, timeout=self.timeout)
                
                # Check content type
                content_type = head_response.headers.get('content-type', '').lower()
                if not any(img_type in content_type for img_type in ['image/', 'application/octet-stream']):
                    logger.debug(f"Skipping non-image content: {url} (content-type: {content_type})")
                    continue
                
                # Check file size
                content_length = head_response.headers.get('content-length')
                if content_length and int(content_length) > self.max_file_size:
                    logger.debug(f"Skipping large file: {url} ({content_length} bytes)")
                    continue
                
                # Download the image
                response = self.session.get(url, timeout=self.timeout, stream=True)
                response.raise_for_status()
                
                # Generate filename using URL hash to avoid naming conflicts
                url_hash = hashlib.md5(url.encode()).hexdigest()[:12]
                
                # Try to determine file extension from content type or URL
                extension = self._get_file_extension(url, content_type)
                filename = f"image_{url_hash}{extension}"
                file_path = os.path.join(temp_dir, filename)
                
                # Download with size limit
                downloaded_size = 0
                with open(file_path, 'wb') as f:
                    for chunk in response.iter_content(chunk_size=8192):
                        if chunk:
                            downloaded_size += len(chunk)
                            if downloaded_size > self.max_file_size:
                                logger.debug(f"File too large during download: {url}")
                                os.remove(file_path)
                                break
                            f.write(chunk)
                    else:
                        # Verify it's actually an image by trying to open it
                        try:
                            with Image.open(file_path) as img:
                                # Verify image can be opened
                                img.verify()
                            
                            downloaded_images.append((file_path, url))
                            logger.debug(f"Successfully downloaded: {filename}")
                            
                        except Exception as e:
                            logger.debug(f"Invalid image file, removing: {file_path} - {str(e)}")
                            if os.path.exists(file_path):
                                os.remove(file_path)
                
            except Exception as e:
                logger.debug(f"Error downloading image from {url}: {str(e)}")
                continue
        
        logger.info(f"Successfully downloaded {len(downloaded_images)} images")
        return downloaded_images
    
    def _get_file_extension(self, url: str, content_type: str) -> str:
        """
        Determine file extension from URL or content type.
        
        Args:
            url: Image URL
            content_type: HTTP content type header
            
        Returns:
            File extension including the dot (e.g., '.jpg')
        """
        # First try to get extension from URL
        parsed = urlparse(url)
        path = parsed.path.lower()
        
        # Common extensions
        for ext in ['.jpg', '.jpeg', '.png', '.gif', '.bmp', '.webp', '.svg', '.tiff', '.ico']:
            if path.endswith(ext):
                return ext
        
        # Try to determine from content type
        content_type_map = {
            'image/jpeg': '.jpg',
            'image/jpg': '.jpg',
            'image/png': '.png',
            'image/gif': '.gif',
            'image/bmp': '.bmp',
            'image/webp': '.webp',
            'image/svg+xml': '.svg',
            'image/tiff': '.tiff',
            'image/x-icon': '.ico',
            'image/vnd.microsoft.icon': '.ico'
        }
        
        return content_type_map.get(content_type.lower(), '.jpg')
    
    def cleanup_temp_dir(self, temp_dir: str):
        """
        Clean up temporary directory and all its contents.
        
        Args:
            temp_dir: Directory to clean up
        """
        try:
            import shutil
            shutil.rmtree(temp_dir)
            logger.info(f"Cleaned up temporary directory: {temp_dir}")
        except Exception as e:
            logger.warning(f"Error cleaning up temporary directory {temp_dir}: {str(e)}")


def extract_images_from_website(url: str, temp_dir: str = None, 
                               timeout: int = 10, max_file_size: int = 10 * 1024 * 1024) -> List[Tuple[str, str]]:
    """
    Convenience function to extract images from a website URL.
    
    Args:
        url: Website URL to extract images from
        temp_dir: Directory to save images (if None, creates temp dir)
        timeout: Request timeout in seconds
        max_file_size: Maximum file size to download in bytes
        
    Returns:
        List of tuples containing (local_file_path, original_url)
    """
    extractor = WebImageExtractor(timeout=timeout, max_file_size=max_file_size)
    return extractor.extract_images_from_url(url, temp_dir)


if __name__ == "__main__":
    # Example usage
    logging.basicConfig(level=logging.INFO)
    
    # Example URL (replace with actual URL for testing)
    test_url = "https://example.com"
    
    try:
        images = extract_images_from_website(test_url)
        print(f"Downloaded {len(images)} images:")
        for local_path, original_url in images:
            print(f"  {local_path} <- {original_url}")
    except Exception as e:
        print(f"Error: {str(e)}")
