"""
Text Inference Module for FinCrime Guardian

Handles LLM-based text classification and explanation generation.
Runs on Snapdragon NPU via ONNX Runtime with QNN provider.
"""

import numpy as np
import onnxruntime as ort
from typing import List, Dict, Tuple, Optional
import time
import re
from pathlib import Path
import os


class TextInferenceEngine:
    """
    Text inference engine using small LLM (Gemma/Phi-3-mini).
    
    Supports:
    - Text classification (fraud/scam detection)
    - Risk explanation generation
    - URL/email validation
    """
    
    FRAUD_PATTERNS = [
        r'\b\d{4}[\s-]?\d{4}[\s-]?\d{4}[\s-]?\d{4}\b',  # Credit card patterns
        r'\b\d{3}-\d{2}-\d{4}\b',  # SSN pattern
        r'\b\w+@\w+\.(com|org|net)\b',  # Email addresses (simple)
        r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+',  # URLs
    ]
    
    SUSPICIOUS_DOMAINS = [
        'bit.ly', 'tinyurl.com', 'short.link', 't.co',
        'verify-', 'secure-', 'update-', 'action-required'
    ]
    
    def __init__(
        self,
        slm_model_path: str,
        use_npu: bool = True,
        max_length: int = 512
    ):
        """
        Initialize text inference engine.
        
        Args:
            slm_model_path: Path to small LLM ONNX model
            use_npu: Whether to use Qualcomm NPU
            max_length: Maximum input text length (tokens)
        """
        self.slm_model_path = slm_model_path
        self.use_npu = use_npu
        self.max_length = max_length
        
        # Initialize SLM session with NPU priority
        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        
        # Try NPU first, then fallback to CPU
        if use_npu:
            available_providers = ort.get_available_providers()
            if 'QNNExecutionProvider' in available_providers:
                providers = ['QNNExecutionProvider', 'CPUExecutionProvider']
                print("✓ Attempting to use Qualcomm NPU for SLM (QNNExecutionProvider)")
            elif 'QNN' in str(available_providers):
                providers = [p for p in available_providers if 'QNN' in p.upper()] + ['CPUExecutionProvider']
                print(f"✓ Attempting to use NPU provider: {providers[0]}")
            else:
                providers = ['CPUExecutionProvider']
                print("⚠ QNNExecutionProvider not available for SLM - using CPU")
        else:
            providers = ['CPUExecutionProvider']
        
        try:
            if slm_model_path and Path(slm_model_path).exists():
                self.slm_session = ort.InferenceSession(
                    slm_model_path,
                    sess_options=sess_options,
                    providers=providers
                )
                actual_providers = self.slm_session.get_providers()
                print(f"✓ SLM model loaded from {slm_model_path}")
                print(f"✓ Active providers: {actual_providers}")
                if 'QNN' in str(actual_providers):
                    print("  🚀 NPU ACCELERATION ACTIVE")
            else:
                print(f"⚠ SLM model not found: {slm_model_path}")
                print("  Using rule-based classification (demo mode)")
                self.slm_session = None
        except Exception as e:
            print(f"⚠ Could not load SLM model: {e}")
            print("  Falling back to rule-based classification for development")
            self.slm_session = None
        
        # Performance tracking
        self.inference_times = []
    
    def preprocess_text(self, text: str) -> np.ndarray:
        """
        Preprocess text for LLM input (tokenization).
        
        Args:
            text: Input text string
            
        Returns:
            Token IDs as numpy array
        """
        # Simplified tokenization - in production use proper tokenizer
        # For now, we'll create a simple character-level representation
        
        # Clean text
        text = text.strip()[:self.max_length * 4]  # Rough character limit
        
        # Simple tokenization (character IDs)
        # In production, use HuggingFace tokenizer matching the model
        tokens = [ord(c) % 1000 for c in text[:self.max_length]]
        
        # Pad or truncate to max_length
        if len(tokens) < self.max_length:
            tokens = tokens + [0] * (self.max_length - len(tokens))
        else:
            tokens = tokens[:self.max_length]
        
        return np.array(tokens, dtype=np.int64)
    
    def classify_text(self, text: str) -> Tuple[str, float, float]:
        """
        Classify text as fraud/scam or legitimate.
        
        Args:
            text: Input text to classify
            
        Returns:
            Tuple of (classification, confidence, inference_time_ms)
        """
        start_time = time.time()
        
        if self.slm_session is None:
            # Rule-based classification for development
            score = self._rule_based_classification(text)
            classification = "fraud" if score > 0.5 else "legitimate"
            confidence = abs(score - 0.5) * 2.0  # Normalize confidence
            inference_time = (time.time() - start_time) * 1000
            return classification, confidence, inference_time
        
        # Preprocess
        token_ids = self.preprocess_text(text)
        
        # Prepare input
        input_name = self.slm_session.get_inputs()[0].name
        input_shape = self.slm_session.get_inputs()[0].shape
        
        # Reshape if needed
        if len(input_shape) == 1:
            input_data = token_ids
        else:
            input_data = np.expand_dims(token_ids, axis=0)
        
        try:
            # Run inference
            outputs = self.slm_session.run(None, {input_name: input_data})
            
            # Postprocess outputs (simplified)
            # In production, use proper model output parsing
            # Assuming output is logits for [legitimate, fraud]
            if outputs and len(outputs) > 0:
                logits = outputs[0]
                if len(logits.shape) > 1:
                    logits = logits[0]  # Remove batch dimension
                
                # Softmax to get probabilities
                probs = self._softmax(logits)
                fraud_prob = probs[1] if len(probs) > 1 else 0.5
                
                classification = "fraud" if fraud_prob > 0.5 else "legitimate"
                confidence = abs(fraud_prob - 0.5) * 2.0
            else:
                # Fallback
                score = self._rule_based_classification(text)
                classification = "fraud" if score > 0.5 else "legitimate"
                confidence = abs(score - 0.5) * 2.0
                
        except Exception as e:
            print(f"Classification error: {e}")
            score = self._rule_based_classification(text)
            classification = "fraud" if score > 0.5 else "legitimate"
            confidence = abs(score - 0.5) * 2.0
        
        inference_time = (time.time() - start_time) * 1000
        self.inference_times.append(inference_time)
        
        return classification, confidence, inference_time
    
    def _rule_based_classification(self, text: str) -> float:
        """Rule-based fraud detection (fallback when model unavailable)."""
        text_lower = text.lower()
        score = 0.0
        
        # Check for suspicious patterns
        fraud_indicators = [
            'verify account', 'suspended', 'locked', 'expire',
            'click link', 'urgent', 'immediately', 'act now',
            'wire transfer', 'gift card', 'bitcoin', 'crypto',
            'refund', 'prize', 'winner', 'congratulations',
            'fbi', 'irs', 'legal action', 'arrest warrant'
        ]
        
        for indicator in fraud_indicators:
            if indicator in text_lower:
                score += 0.1
        
        # Check for suspicious URLs
        urls = re.findall(self.FRAUD_PATTERNS[3], text)
        for url in urls:
            if any(domain in url.lower() for domain in self.SUSPICIOUS_DOMAINS):
                score += 0.3
        
        # Check for personal info patterns
        if re.search(self.FRAUD_PATTERNS[0], text):  # Credit card
            score += 0.2
        if re.search(self.FRAUD_PATTERNS[1], text):  # SSN
            score += 0.3
        
        return min(1.0, score)
    
    def _softmax(self, x: np.ndarray) -> np.ndarray:
        """Compute softmax activation."""
        exp_x = np.exp(x - np.max(x))
        return exp_x / np.sum(exp_x)
    
    def extract_urls(self, text: str) -> List[Dict[str, str]]:
        """
        Extract and analyze URLs from text.
        
        Args:
            text: Input text
            
        Returns:
            List of URL dictionaries with analysis
        """
        urls = re.findall(self.FRAUD_PATTERNS[3], text)
        
        url_analysis = []
        for url in urls:
            risk_score = 0.0
            reasons = []
            
            # Check for suspicious domains
            url_lower = url.lower()
            if any(domain in url_lower for domain in self.SUSPICIOUS_DOMAINS):
                risk_score += 0.5
                reasons.append("Shortened or suspicious domain")
            
            # Check for suspicious patterns in URL
            if any(pattern in url_lower for pattern in ['verify', 'secure', 'update', 'action']):
                risk_score += 0.3
                reasons.append("Suspicious URL keywords")
            
            # Check if HTTPS
            if not url.startswith('https'):
                risk_score += 0.2
                reasons.append("Not using HTTPS")
            
            url_analysis.append({
                'url': url,
                'risk_score': min(1.0, risk_score),
                'reasons': reasons
            })
        
        return url_analysis
    
    def generate_explanation(
        self,
        risk_score: float,
        evidence: Dict,
        classification: str
    ) -> str:
        """
        Generate human-readable explanation of risk.
        
        Args:
            risk_score: Overall risk score [0, 1]
            evidence: Evidence dictionary from fusion
            classification: Text classification result
            
        Returns:
            Human-readable explanation string
        """
        explanation_parts = []
        
        if risk_score > 0.7:
            explanation_parts.append("🚨 CRITICAL RISK DETECTED")
        elif risk_score > 0.5:
            explanation_parts.append("⚠️ HIGH RISK DETECTED")
        elif risk_score > 0.3:
            explanation_parts.append("⚠️ MEDIUM RISK DETECTED")
        else:
            explanation_parts.append("✅ LOW RISK")
        
        explanation_parts.append(f"\nClassification: {classification.title()}")
        
        # Add evidence details
        if 'urls' in evidence:
            urls = evidence['urls']
            if urls:
                explanation_parts.append(f"\n⚠️ Found {len(urls)} suspicious URL(s)")
                for url_info in urls[:3]:  # Show top 3
                    explanation_parts.append(f"  - {url_info.get('url', 'N/A')}: {url_info.get('reasons', [])}")
        
        if 'keywords' in evidence:
            keywords = evidence['keywords']
            if keywords:
                explanation_parts.append(f"\n⚠️ Detected suspicious keywords: {', '.join(keywords[:5])}")
        
        if 'detections' in evidence:
            detections = evidence['detections']
            if detections:
                explanation_parts.append(f"\n⚠️ Visual detections: {len(detections)} suspicious objects")
        
        return "\n".join(explanation_parts)
    
    def infer(self, text: str) -> Tuple[Dict, float]:
        """
        Complete text inference pipeline.
        
        Args:
            text: Input text to analyze
            
        Returns:
            Tuple of (result_dict, total_time_ms)
        """
        start_time = time.time()
        
        # Classify
        classification, confidence, classify_time = self.classify_text(text)
        
        # Extract URLs
        urls = self.extract_urls(text)
        
        # Compute risk score
        text_score = 0.7 if classification == "fraud" else 0.1
        text_score = max(text_score, confidence if classification == "fraud" else (1.0 - confidence))
        
        # Factor in URL risk
        if urls:
            max_url_risk = max(url['risk_score'] for url in urls)
            text_score = max(text_score, max_url_risk * 0.8)
        
        total_time = (time.time() - start_time) * 1000
        
        result = {
            'classification': classification,
            'confidence': confidence,
            'text_score': text_score,
            'urls': urls,
            'url_count': len(urls),
            'suspicious_urls': [u for u in urls if u['risk_score'] > 0.5]
        }
        
        return result, total_time
    
    def get_average_inference_time(self) -> float:
        """Get average inference time in milliseconds."""
        return np.mean(self.inference_times) if self.inference_times else 0.0

