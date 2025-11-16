"""
Main Application Entry Point for FinCrime Guardian

Orchestrates multi-modality fraud detection pipeline.
All processing runs on-device using Snapdragon NPU.
"""

import sys
import time
import numpy as np
from pathlib import Path
from typing import Optional, Dict, List

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from app.camera import CameraCapture
from app.audio import AudioCapture
from src.inference.vision import VisionInferenceEngine
from src.inference.audio import AudioInferenceEngine
from src.inference.text import TextInferenceEngine
from src.fusion.fuse import RiskFusionEngine, ModalityScore
from src.utils.ocr import OCRProcessor
from src.utils.logger import EncryptedLogger


class FinCrimeGuardian:
    """
    Main FinCrime Guardian application.
    
    Coordinates multi-modality fraud detection:
    - Vision (YOLOv8 for object/tamper detection)
    - Audio (Whisper for transcription + keyword detection)
    - Text (SLM for classification)
    - OCR (Text extraction from images)
    - Risk Fusion (Unified risk scoring)
    """
    
    def __init__(
        self,
        models_dir: str = "models",
        use_npu: bool = True,
        demo_mode: bool = False
    ):
        """
        Initialize FinCrime Guardian application.
        
        Args:
            models_dir: Directory containing ONNX models
            use_npu: Whether to use Qualcomm NPU
            demo_mode: Run in demo mode (mock models if unavailable)
        """
        self.models_dir = Path(models_dir)
        self.use_npu = use_npu
        self.demo_mode = demo_mode
        
        # Initialize logger
        self.logger = EncryptedLogger()
        
        # Initialize inference engines
        print("Initializing inference engines...")
        print(f"NPU mode: {'ENABLED' if use_npu else 'DISABLED'}")
        
        # Check available providers
        import onnxruntime as ort
        available_providers = ort.get_available_providers()
        print(f"Available ONNX Runtime providers: {available_providers}")
        if use_npu and 'QNNExecutionProvider' not in available_providers:
            print("\n⚠ WARNING: QNNExecutionProvider not found!")
            print("  NPU acceleration requires Qualcomm QNN SDK.")
            print("  See: https://developer.qualcomm.com/docs/qnn/")
            print("  Continuing with CPU fallback...\n")
        
        # Vision engine
        vision_model = self.models_dir / "yolov8n_int8.onnx"
        self.vision_engine = VisionInferenceEngine(
            model_path=str(vision_model) if vision_model.exists() else None,
            use_npu=use_npu
        ) if not demo_mode or vision_model.exists() else VisionInferenceEngine(None, use_npu=use_npu)
        
        # Audio engine
        audio_model = self.models_dir / "whisper_tiny_quant.onnx"
        self.audio_engine = AudioInferenceEngine(
            whisper_model_path=str(audio_model) if audio_model.exists() else None,
            use_npu=use_npu
        ) if not demo_mode or audio_model.exists() else AudioInferenceEngine(None, use_npu=use_npu)
        
        # Text engine
        text_model = self.models_dir / "slm_small.onnx"
        self.text_engine = TextInferenceEngine(
            slm_model_path=str(text_model) if text_model.exists() else None,
            use_npu=use_npu
        ) if not demo_mode or text_model.exists() else TextInferenceEngine(None, use_npu=use_npu)
        
        # OCR processor
        ocr_model = self.models_dir / "ocr_model.onnx"
        self.ocr_processor = OCRProcessor(
            ocr_model_path=str(ocr_model) if ocr_model.exists() else None,
            use_npu=use_npu,
            use_tesseract=True
        )
        
        # Risk fusion engine
        self.fusion_engine = RiskFusionEngine()
        
        # Capture modules
        self.camera: Optional[CameraCapture] = None
        self.audio_capture: Optional[AudioCapture] = None
        
        # State
        self.is_running = False
        self.last_frame: Optional[np.ndarray] = None
        self.last_audio_chunk: Optional[np.ndarray] = None
        
        print("Initialization complete!")
    
    def start_capture(self, camera_id: int = 0):
        """Start camera and audio capture."""
        print("Starting capture modules...")
        
        # Start camera
        try:
            self.camera = CameraCapture(camera_id=camera_id, fps=30)
            self.camera.start()
            print(f"Camera {camera_id} started")
        except Exception as e:
            print(f"Warning: Failed to start camera: {e}")
            self.camera = None
        
        # Start audio
        try:
            self.audio_capture = AudioCapture(sample_rate=16000)
            self.audio_capture.start()
            print("Audio capture started")
        except Exception as e:
            print(f"Warning: Failed to start audio: {e}")
            self.audio_capture = None
        
        self.is_running = True
    
    def stop_capture(self):
        """Stop camera and audio capture."""
        print("Stopping capture modules...")
        
        if self.camera:
            self.camera.stop()
            self.camera = None
        
        if self.audio_capture:
            self.audio_capture.stop()
            self.audio_capture = None
        
        self.is_running = False
    
    def process_frame(self, frame: np.ndarray) -> Dict:
        """
        Process a single video frame.
        
        Args:
            frame: Input BGR image frame
            
        Returns:
            Dictionary with detection results
        """
        # Vision inference
        detections, vision_time = self.vision_engine.infer(frame)
        
        # Compute tamper score
        tamper_score = self.vision_engine.compute_tamper_score(frame, detections)
        
        # Detect QR codes
        qr_codes = self.vision_engine.detect_qr_codes(frame)
        
        # OCR processing
        ocr_result = self.ocr_processor.process_image(frame)
        
        # Compute OCR/URL risk
        url_risk = 0.0
        suspicious_urls = []
        
        if ocr_result['urls']:
            for url_info in ocr_result['urls']:
                url = url_info['url']
                # Simple URL risk scoring
                url_lower = url.lower()
                if any(domain in url_lower for domain in ['bit.ly', 'tinyurl', 'verify-', 'secure-']):
                    url_risk = max(url_risk, 0.7)
                    suspicious_urls.append(url)
        
        # Text classification on OCR text
        text_result = None
        text_score = 0.0
        
        if ocr_result['text']:
            text_result, text_time = self.text_engine.infer(ocr_result['text'])
            text_score = text_result['text_score']
        
        # Create modality scores
        modality_scores = []
        
        # Vision score
        vision_mod_score = ModalityScore(
            name='vision',
            score=tamper_score,
            confidence=0.8 if detections else 0.5,
            evidence={
                'detections': detections,
                'qr_codes': qr_codes,
                'count': len(detections)
            },
            timestamp=time.time()
        )
        modality_scores.append(vision_mod_score)
        
        # OCR/URL score
        ocr_mod_score = ModalityScore(
            name='ocr_url',
            score=url_risk,
            confidence=ocr_result['confidence'],
            evidence={
                'text': ocr_result['text'],
                'urls': ocr_result['urls'],
                'suspicious_urls': suspicious_urls,
                'emails': ocr_result['emails'],
                'phone_numbers': ocr_result['phone_numbers']
            },
            timestamp=time.time()
        )
        modality_scores.append(ocr_mod_score)
        
        # Text score (if available)
        if text_result:
            text_mod_score = ModalityScore(
                name='text',
                score=text_score,
                confidence=text_result['confidence'],
                evidence={
                    'classification': text_result['classification'],
                    'urls': text_result['urls'],
                    'keywords': []  # Can add keyword extraction
                },
                timestamp=time.time()
            )
            modality_scores.append(text_mod_score)
        
        # Fuse scores
        fusion_result = self.fusion_engine.fuse_scores(modality_scores)
        
        # Log if threshold breached
        if fusion_result.threshold_breach:
            self.logger.log_risk_event(
                risk_score=fusion_result.unified_score,
                classification='HIGH_RISK' if fusion_result.unified_score > 0.8 else 'MEDIUM_RISK',
                evidence=fusion_result.raw_evidence,
                explanation=fusion_result.explanation,
                modality_scores={mod.name: mod.score for mod in modality_scores}
            )
        
        return {
            'fusion_result': fusion_result,
            'detections': detections,
            'ocr_result': ocr_result,
            'text_result': text_result,
            'qr_codes': qr_codes,
            'modality_scores': {mod.name: mod.score for mod in modality_scores},
            'vision_time_ms': vision_time,
            'processing_time_ms': vision_time + (text_result.get('time', 0) if text_result else 0)
        }
    
    def process_audio(self, audio: np.ndarray) -> Dict:
        """
        Process audio chunk.
        
        Args:
            audio: Audio samples (16kHz, mono)
            
        Returns:
            Dictionary with audio analysis results
        """
        # Audio inference
        audio_result, audio_time = self.audio_engine.infer(audio)
        
        # Text classification on transcript
        text_result = None
        text_score = 0.0
        
        if audio_result['transcript']:
            text_result, text_time = self.text_engine.infer(audio_result['transcript'])
            text_score = text_result['text_score']
        
        # Create modality scores
        modality_scores = []
        
        # Audio score
        audio_mod_score = ModalityScore(
            name='audio',
            score=audio_result['audio_score'],
            confidence=audio_result['confidence'],
            evidence={
                'transcript': audio_result['transcript'],
                'keywords': audio_result['keywords'],
                'keyword_score': audio_result['keyword_score'],
                'urgency_score': audio_result['urgency_score']
            },
            timestamp=time.time()
        )
        modality_scores.append(audio_mod_score)
        
        # Text score (from transcript)
        if text_result:
            text_mod_score = ModalityScore(
                name='text',
                score=text_score,
                confidence=text_result['confidence'],
                evidence={
                    'classification': text_result['classification'],
                    'source': 'transcript'
                },
                timestamp=time.time()
            )
            modality_scores.append(text_mod_score)
        
        # Fuse scores
        fusion_result = self.fusion_engine.fuse_scores(modality_scores)
        
        # Log if threshold breached
        if fusion_result.threshold_breach:
            self.logger.log_risk_event(
                risk_score=fusion_result.unified_score,
                classification='HIGH_RISK' if fusion_result.unified_score > 0.8 else 'MEDIUM_RISK',
                evidence=fusion_result.raw_evidence,
                explanation=fusion_result.explanation,
                modality_scores={mod.name: mod.score for mod in modality_scores}
            )
        
        return {
            'fusion_result': fusion_result,
            'audio_result': audio_result,
            'text_result': text_result,
            'modality_scores': {mod.name: mod.score for mod in modality_scores},
            'processing_time_ms': audio_time + (text_result.get('time', 0) if text_result else 0)
        }
    
    def process_image(self, image_path: str) -> Dict:
        """
        Process a single image file (screenshot/upload).
        
        Args:
            image_path: Path to image file
            
        Returns:
            Dictionary with detection results
        """
        import cv2
        
        image = cv2.imread(image_path)
        if image is None:
            return {'error': 'Failed to load image'}
        
        return self.process_frame(image)
    
    def run_main_loop(self, callback: Optional[callable] = None):
        """
        Main processing loop.
        
        Args:
            callback: Optional callback function for results
        """
        if not self.is_running:
            print("Warning: Capture not started. Call start_capture() first.")
            return
        
        print("Starting main processing loop...")
        print("Press Ctrl+C to stop")
        
        frame_interval = 1.0 / 5  # Process every 5th frame (5 FPS processing)
        audio_interval = 3.0  # Process audio every 3 seconds
        
        last_frame_time = 0
        last_audio_time = 0
        
        try:
            while self.is_running:
                current_time = time.time()
                
                # Process video frame
                if self.camera and (current_time - last_frame_time) >= frame_interval:
                    frame = self.camera.get_frame()
                    if frame is not None:
                        result = self.process_frame(frame)
                        
                        if callback:
                            callback('frame', result)
                        else:
                            self._print_result('frame', result)
                        
                        last_frame_time = current_time
                
                # Process audio
                if self.audio_capture and (current_time - last_audio_time) >= audio_interval:
                    audio = self.audio_capture.get_buffer(duration=3.0)
                    if len(audio) > 0:
                        result = self.process_audio(audio)
                        
                        if callback:
                            callback('audio', result)
                        else:
                            self._print_result('audio', result)
                        
                        last_audio_time = current_time
                
                time.sleep(0.1)  # Small sleep to prevent CPU spinning
        
        except KeyboardInterrupt:
            print("\nStopping...")
            self.stop_capture()
    
    def _print_result(self, modality: str, result: Dict):
        """Print result to console (simplified)."""
        if 'fusion_result' in result:
            fr = result['fusion_result']
            print(f"\n[{modality.upper()}] Risk Score: {fr.unified_score:.2f} | {fr.explanation[:100]}")


def main():
    """Main entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(description='FinCrime Guardian - On-Device Fraud Detection')
    parser.add_argument('--models-dir', type=str, default='models', help='Directory containing ONNX models')
    parser.add_argument('--camera-id', type=int, default=0, help='Camera device ID')
    parser.add_argument('--no-npu', action='store_true', help='Disable NPU (use CPU only)')
    parser.add_argument('--demo-mode', action='store_true', help='Run in demo mode (mock models)')
    parser.add_argument('--image', type=str, help='Process single image file instead of camera')
    
    args = parser.parse_args()
    
    # Initialize application
    app = FinCrimeGuardian(
        models_dir=args.models_dir,
        use_npu=not args.no_npu,
        demo_mode=args.demo_mode
    )
    
    # Process single image if provided
    if args.image:
        print(f"Processing image: {args.image}")
        result = app.process_image(args.image)
        print(f"\nResult: Risk Score = {result.get('fusion_result', {}).get('unified_score', 0.0):.2f}")
        return
    
    # Start capture and run main loop
    try:
        app.start_capture(camera_id=args.camera_id)
        app.run_main_loop()
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        app.stop_capture()


if __name__ == '__main__':
    main()

