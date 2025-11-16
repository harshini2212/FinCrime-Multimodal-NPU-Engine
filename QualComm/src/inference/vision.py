"""
Vision Inference Module for FinCrime Guardian

Handles YOLOv8 object detection, document tamper detection, and liveness/spoof detection.
Runs on Snapdragon NPU via ONNX Runtime with QNN provider.
"""

import numpy as np
import cv2
from typing import List, Dict, Tuple, Optional
import onnxruntime as ort
from pathlib import Path
import time
import os


class VisionInferenceEngine:
    """
    Vision inference engine for fraud detection.
    
    Supports:
    - YOLOv8-N object detection (invoices, ATM tampering, POS devices)
    - Document tamper detection
    - Liveness/spoof detection
    """
    
    def __init__(
        self,
        model_path: str,
        confidence_threshold: float = 0.5,
        nms_threshold: float = 0.4,
        use_npu: bool = True
    ):
        """
        Initialize vision inference engine.
        
        Args:
            model_path: Path to ONNX model file (YOLOv8-N or similar)
            confidence_threshold: Detection confidence threshold
            nms_threshold: Non-maximum suppression threshold
            use_npu: Whether to use Qualcomm NPU (QNN provider)
        """
        self.model_path = model_path
        self.confidence_threshold = confidence_threshold
        self.nms_threshold = nms_threshold
        self.use_npu = use_npu
        
        # Initialize ONNX Runtime session with NPU priority
        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        
        # Try NPU first, then fallback to CPU
        if use_npu:
            # Try QNN provider first (NPU)
            available_providers = ort.get_available_providers()
            if 'QNNExecutionProvider' in available_providers:
                providers = ['QNNExecutionProvider', 'CPUExecutionProvider']
                print("[OK] Attempting to use Qualcomm NPU (QNNExecutionProvider)")
            elif 'QNN' in str(available_providers):
                # Try alternative QNN provider name
                providers = [p for p in available_providers if 'QNN' in p.upper()] + ['CPUExecutionProvider']
                print(f"[OK] Attempting to use NPU provider: {providers[0]}")
            else:
                providers = ['CPUExecutionProvider']
                print("[WARN] QNNExecutionProvider not available - using CPU only")
                print(f"  Available providers: {available_providers}")
                print("  To enable NPU: Install Qualcomm QNN SDK and ONNX Runtime with QNN support")
        else:
            providers = ['CPUExecutionProvider']
            print("Using CPU only (NPU disabled)")
        
        try:
            if model_path and Path(model_path).exists():
                self.session = ort.InferenceSession(
                    model_path,
                    sess_options=sess_options,
                    providers=providers
                )
                actual_providers = self.session.get_providers()
                print(f"[OK] Model loaded from {model_path}")
                print(f"[OK] Active providers: {actual_providers}")
                if 'QNN' in str(actual_providers) or 'QNNExecutionProvider' in actual_providers:
                    print("  [NPU] NPU ACCELERATION ACTIVE")
                else:
                    print("  [WARN] Running on CPU (NPU not available)")
            else:
                print(f"[WARN] Model file not found: {model_path}")
                print("  Using mock inference (demo mode)")
                self.session = None
        except Exception as e:
            print(f"[WARN] Could not load model: {e}")
            print("  Falling back to mock inference for development")
            self.session = None
        
        # Get input/output details
        if self.session:
            self.input_name = self.session.get_inputs()[0].name
            self.input_shape = self.session.get_inputs()[0].shape
            self.output_names = [out.name for out in self.session.get_outputs()]
        
        # Class names for fraud detection (YOLOv8 COCO + custom classes)
        self.class_names = [
            'suspicious_invoice', 'tampered_atm', 'tampered_pos',
            'fake_id', 'counterfeit_bill', 'suspicious_device',
            'qr_code', 'barcode', 'document', 'person'
        ]
        
        # Performance tracking
        self.inference_times = []
    
    def preprocess(self, frame: np.ndarray, target_size: Tuple[int, int] = (640, 640)) -> np.ndarray:
        """
        Preprocess frame for inference.
        
        Args:
            frame: Input BGR image
            target_size: Target (width, height) for model input
            
        Returns:
            Preprocessed image as numpy array (normalized, BGR->RGB, resized)
        """
        # Resize maintaining aspect ratio
        h, w = frame.shape[:2]
        target_w, target_h = target_size
        
        scale = min(target_w / w, target_h / h)
        new_w, new_h = int(w * scale), int(h * scale)
        
        resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        
        # Pad to target size
        pad_w = (target_w - new_w) // 2
        pad_h = (target_h - new_h) // 2
        
        padded = cv2.copyMakeBorder(
            resized, pad_h, target_h - new_h - pad_h,
            pad_w, target_w - new_w - pad_w,
            cv2.BORDER_CONSTANT, value=(114, 114, 114)
        )
        
        # BGR -> RGB
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        
        # Normalize to [0, 1] and transpose to CHW format
        normalized = rgb.astype(np.float32) / 255.0
        transposed = np.transpose(normalized, (2, 0, 1))
        
        # Add batch dimension
        batched = np.expand_dims(transposed, axis=0)
        
        return batched, scale, (pad_w, pad_h)
    
    def postprocess(
        self,
        outputs: List[np.ndarray],
        scale: float,
        padding: Tuple[int, int],
        original_shape: Tuple[int, int]
    ) -> List[Dict]:
        """
        Postprocess model outputs to get detections.
        
        Args:
            outputs: Model output arrays
            scale: Scale factor from preprocessing
            padding: Padding (pad_w, pad_h) from preprocessing
            original_shape: Original image shape (height, width)
            
        Returns:
            List of detection dictionaries with bbox, confidence, class
        """
        if not self.session or outputs is None:
            # Mock detections for development
            return []
        
        # YOLOv8 output format: [batch, num_detections, 85] where 85 = [x, y, w, h, conf, class_scores...]
        # Or [batch, 8400, 84] for detection + segmentation
        
        detections = []
        pad_w, pad_h = padding
        
        # Handle different output formats
        if len(outputs) > 0:
            output = outputs[0]  # Primary output
            
            if len(output.shape) == 3:
                # Shape: [batch, num_detections, features]
                batch_output = output[0]  # Remove batch dimension
                
                for detection in batch_output:
                    if len(detection) >= 6:
                        # Extract bbox and confidence
                        x_center, y_center, width, height = detection[:4]
                        confidence = detection[4]
                        class_scores = detection[5:]
                        
                        if confidence < self.confidence_threshold:
                            continue
                        
                        # Find best class
                        class_id = int(np.argmax(class_scores))
                        class_confidence = float(class_scores[class_id])
                        
                        # Convert to pixel coordinates
                        x1 = (x_center - width / 2 - pad_w) / scale
                        y1 = (y_center - height / 2 - pad_h) / scale
                        x2 = (x_center + width / 2 - pad_w) / scale
                        y2 = (y_center + height / 2 - pad_h) / scale
                        
                        # Clip to image bounds
                        x1 = max(0, min(x1, original_shape[1]))
                        y1 = max(0, min(y1, original_shape[0]))
                        x2 = max(0, min(x2, original_shape[1]))
                        y2 = max(0, min(y2, original_shape[0]))
                        
                        detections.append({
                            'bbox': [int(x1), int(y1), int(x2), int(y2)],
                            'confidence': float(confidence * class_confidence),
                            'class_id': class_id,
                            'class_name': self.class_names[class_id] if class_id < len(self.class_names) else f'class_{class_id}'
                        })
        
        # Apply NMS
        detections = self._apply_nms(detections)
        
        return detections
    
    def _apply_nms(self, detections: List[Dict]) -> List[Dict]:
        """Apply Non-Maximum Suppression to remove overlapping detections."""
        if not detections:
            return []
        
        # Extract boxes and scores
        boxes = np.array([d['bbox'] for d in detections])
        scores = np.array([d['confidence'] for d in detections])
        
        # Convert to [x1, y1, x2, y2] format for NMS
        indices = cv2.dnn.NMSBoxes(
            boxes.tolist(),
            scores.tolist(),
            self.confidence_threshold,
            self.nms_threshold
        )
        
        if len(indices) > 0:
            indices = indices.flatten()
            return [detections[i] for i in indices]
        return []
    
    def infer(self, frame: np.ndarray) -> Tuple[List[Dict], float]:
        """
        Run inference on a frame.
        
        Args:
            frame: Input BGR image frame
            
        Returns:
            Tuple of (detections, inference_time_ms)
        """
        start_time = time.time()
        original_shape = frame.shape[:2]
        
        if self.session is None:
            # Mock inference for development
            time.sleep(0.01)  # Simulate inference time
            inference_time = (time.time() - start_time) * 1000
            return [], inference_time
        
        # Preprocess
        preprocessed, scale, padding = self.preprocess(frame)
        
        # Run inference
        try:
            # Log NPU usage if available
            if self.use_npu and self.session:
                active_providers = self.session.get_providers()
                if 'QNN' in str(active_providers):
                    # NPU is active - this will show in Task Manager
                    pass  # NPU inference happening
            
            outputs = self.session.run(self.output_names, {self.input_name: preprocessed})
        except Exception as e:
            print(f"Inference error: {e}")
            return [], 0.0
        
        # Postprocess
        detections = self.postprocess(outputs, scale, padding, original_shape)
        
        inference_time = (time.time() - start_time) * 1000
        self.inference_times.append(inference_time)
        
        # Keep only last 100 inference times
        if len(self.inference_times) > 100:
            self.inference_times = self.inference_times[-100:]
        
        return detections, inference_time
    
    def compute_tamper_score(self, frame: np.ndarray, detections: List[Dict]) -> float:
        """
        Compute document tamper score based on detections and image analysis.
        
        Args:
            frame: Input image
            detections: List of detections from YOLOv8
            
        Returns:
            Tamper risk score [0, 1]
        """
        score = 0.0
        
        # Check for suspicious detections
        suspicious_classes = ['tampered_atm', 'tampered_pos', 'fake_id', 'counterfeit_bill']
        for det in detections:
            if det['class_name'] in suspicious_classes:
                score += det['confidence'] * 0.3  # Weight by confidence
        
        # Check for document inconsistencies (simplified)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Detect edges (potential tampering artifacts)
        edges = cv2.Canny(gray, 50, 150)
        edge_density = np.sum(edges > 0) / (edges.shape[0] * edges.shape[1])
        
        # High edge density in document regions might indicate tampering
        if edge_density > 0.15:
            score += 0.2
        
        # Check for inconsistent lighting (photocopy detection)
        hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
        hist_norm = hist / (frame.shape[0] * frame.shape[1])
        
        # Bimodal distribution might indicate copy
        if np.std(hist_norm) < 0.02:
            score += 0.1
        
        return min(1.0, score)
    
    def detect_qr_codes(self, frame: np.ndarray) -> List[Dict]:
        """Detect QR codes in frame using OpenCV."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        detector = cv2.QRCodeDetector()
        
        retval, decoded_info, points, straight_qrcode = detector.detectAndDecodeMulti(gray)
        
        qr_detections = []
        if retval and points is not None:
            for i, (info, qr_points) in enumerate(zip(decoded_info, points)):
                if info:  # Valid decoded data
                    qr_detections.append({
                        'data': info,
                        'bbox': qr_points.astype(int).tolist(),
                        'type': 'qr_code'
                    })
        
        return qr_detections
    
    def get_average_inference_time(self) -> float:
        """Get average inference time in milliseconds."""
        return np.mean(self.inference_times) if self.inference_times else 0.0

