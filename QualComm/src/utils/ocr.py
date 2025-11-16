"""
OCR Utility Module for FinCrime Guardian

Handles text extraction from images using OCR models.
Supports on-device OCR via ONNX models or Tesseract fallback.
"""

import cv2
import numpy as np
from typing import List, Dict, Tuple, Optional
import re
import onnxruntime as ort


class OCRProcessor:
    """
    OCR processor for text extraction and URL detection.
    
    Supports:
    - On-device OCR models (ONNX)
    - Tesseract OCR (fallback)
    - URL and email extraction
    - Text cleanup and normalization
    """
    
    def __init__(
        self,
        ocr_model_path: Optional[str] = None,
        use_npu: bool = True,
        use_tesseract: bool = True
    ):
        """
        Initialize OCR processor.
        
        Args:
            ocr_model_path: Path to OCR ONNX model (optional)
            use_npu: Whether to use Qualcomm NPU
            use_tesseract: Whether to use Tesseract as fallback
        """
        self.ocr_model_path = ocr_model_path
        self.use_npu = use_npu
        self.use_tesseract = use_tesseract
        
        # Initialize OCR model if provided
        self.ocr_session = None
        if ocr_model_path:
            providers = ['QNNExecutionProvider', 'CPUExecutionProvider'] if use_npu else ['CPUExecutionProvider']
            
            sess_options = ort.SessionOptions()
            sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            
            try:
                self.ocr_session = ort.InferenceSession(
                    ocr_model_path,
                    sess_options=sess_options,
                    providers=providers
                )
                print(f"OCR model loaded from {ocr_model_path}")
            except Exception as e:
                print(f"Warning: Could not load OCR model: {e}")
                self.ocr_session = None
        
        # Initialize Tesseract if requested
        self.tesseract_available = False
        if self.use_tesseract:
            try:
                import pytesseract
                self.tesseract_available = True
                self.pytesseract = pytesseract
            except ImportError:
                print("Warning: pytesseract not available. Install with: pip install pytesseract")
                self.tesseract_available = False
    
    def preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """
        Preprocess image for OCR.
        
        Args:
            image: Input BGR image
            
        Returns:
            Preprocessed grayscale image
        """
        # Convert to grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # Apply denoising
        denoised = cv2.fastNlMeansDenoising(gray, None, 10, 7, 21)
        
        # Enhance contrast
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(denoised)
        
        # Binarization (adaptive threshold)
        binary = cv2.adaptiveThreshold(
            enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 11, 2
        )
        
        return binary
    
    def extract_text(self, image: np.ndarray) -> Tuple[str, float]:
        """
        Extract text from image.
        
        Args:
            image: Input BGR image
            
        Returns:
            Tuple of (extracted_text, confidence)
        """
        # Preprocess
        preprocessed = self.preprocess_image(image)
        
        # Try OCR model first
        if self.ocr_session:
            try:
                text, confidence = self._extract_with_model(preprocessed)
                if text.strip():
                    return text, confidence
            except Exception as e:
                print(f"OCR model inference error: {e}")
        
        # Fallback to Tesseract
        if self.tesseract_available:
            try:
                text = self.pytesseract.image_to_string(preprocessed, lang='eng')
                # Rough confidence estimate (Tesseract doesn't always provide confidence easily)
                confidence = 0.7 if text.strip() else 0.0
                return text, confidence
            except Exception as e:
                print(f"Tesseract OCR error: {e}")
        
        # Last resort: return empty
        return "", 0.0
    
    def _extract_with_model(self, image: np.ndarray) -> Tuple[str, float]:
        """Extract text using OCR model (simplified - needs proper implementation)."""
        # This is a placeholder - actual OCR models need proper preprocessing and postprocessing
        # For development, we'll return empty text
        return "", 0.0
    
    def extract_urls(self, text: str) -> List[Dict[str, str]]:
        """
        Extract URLs from text.
        
        Args:
            text: Input text
            
        Returns:
            List of URL dictionaries
        """
        # URL pattern
        url_pattern = r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+'
        
        urls = re.findall(url_pattern, text)
        
        url_list = []
        for url in urls:
            url_list.append({
                'url': url,
                'type': 'http' if url.startswith('http://') else 'https'
            })
        
        return url_list
    
    def extract_emails(self, text: str) -> List[str]:
        """
        Extract email addresses from text.
        
        Args:
            text: Input text
            
        Returns:
            List of email addresses
        """
        email_pattern = r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
        emails = re.findall(email_pattern, text)
        return emails
    
    def extract_phone_numbers(self, text: str) -> List[str]:
        """
        Extract phone numbers from text.
        
        Args:
            text: Input text
            
        Returns:
            List of phone numbers
        """
        # Common phone number patterns
        patterns = [
            r'\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}',  # US format
            r'\+\d{1,3}[-.\s]?\d{1,4}[-.\s]?\d{1,4}[-.\s]?\d{1,9}',  # International
        ]
        
        phones = []
        for pattern in patterns:
            matches = re.findall(pattern, text)
            phones.extend(matches)
        
        return phones
    
    def clean_text(self, text: str) -> str:
        """
        Clean and normalize extracted text.
        
        Args:
            text: Raw extracted text
            
        Returns:
            Cleaned text
        """
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove special characters (keep URLs, emails, etc.)
        # text = re.sub(r'[^\w\s@.:/]', '', text)
        
        # Strip
        text = text.strip()
        
        return text
    
    def process_image(self, image: np.ndarray) -> Dict:
        """
        Complete OCR processing pipeline.
        
        Args:
            image: Input BGR image
            
        Returns:
            Dictionary with extracted text, URLs, emails, etc.
        """
        # Extract text
        text, confidence = self.extract_text(image)
        
        # Clean text
        cleaned_text = self.clean_text(text)
        
        # Extract structured data
        urls = self.extract_urls(cleaned_text)
        emails = self.extract_emails(cleaned_text)
        phones = self.extract_phone_numbers(cleaned_text)
        
        return {
            'text': cleaned_text,
            'raw_text': text,
            'confidence': confidence,
            'urls': urls,
            'emails': emails,
            'phone_numbers': phones
        }

