"""
Demo Script for FinCrime Guardian

Demonstrates fraud detection on sample images and audio.
Useful for judges/hackathon demonstrations.
"""

import sys
from pathlib import Path
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.main import FinCrimeGuardian


def demo_invoice_detection(app: FinCrimeGuardian, image_path: str):
    """Demo: Detect suspicious invoice."""
    print("\n" + "="*60)
    print("DEMO 1: Suspicious Invoice Detection")
    print("="*60)
    
    print(f"\nProcessing image: {image_path}")
    result = app.process_image(image_path)
    
    fusion_result = result.get('fusion_result')
    if fusion_result:
        print(f"\n🚨 Risk Score: {fusion_result.unified_score:.2f}")
        print(f"📊 Explanation: {fusion_result.explanation}")
        print(f"\nTop Contributing Modalities:")
        for name, contribution in fusion_result.top_modalities:
            print(f"  - {name}: {contribution:.3f}")
        
        if fusion_result.threshold_breach:
            print("\n⚠️ ALERT: High risk detected!")
        else:
            print("\n✅ Risk within acceptable range")
    
    detections = result.get('detections', [])
    if detections:
        print(f"\n📦 Detections ({len(detections)}):")
        for det in detections[:5]:  # Show top 5
            print(f"  - {det['class_name']}: {det['confidence']:.2f}")
    
    ocr_result = result.get('ocr_result', {})
    if ocr_result.get('text'):
        print(f"\n📝 Extracted Text: {ocr_result['text'][:200]}...")
    
    if ocr_result.get('urls'):
        print(f"\n🔗 URLs Found ({len(ocr_result['urls'])}):")
        for url_info in ocr_result['urls'][:3]:
            print(f"  - {url_info.get('url', 'N/A')}")


def demo_scam_call(app: FinCrimeGuardian, audio_path: Optional[str] = None):
    """Demo: Detect scam call patterns."""
    print("\n" + "="*60)
    print("DEMO 2: Scam Call Detection")
    print("="*60)
    
    if audio_path and Path(audio_path).exists():
        # Load audio file (simplified - needs proper audio loading)
        print(f"\nProcessing audio: {audio_path}")
        # In production, use librosa or similar to load audio
        # For demo, we'll create dummy audio
        audio = np.random.randn(48000).astype(np.float32) / 10.0
    else:
        print("\nUsing simulated scam call audio...")
        # Simulate scam call transcript
        audio = np.random.randn(48000).astype(np.float32) / 10.0
    
    result = app.process_audio(audio)
    
    audio_result = result.get('audio_result', {})
    if audio_result.get('transcript'):
        print(f"\n📝 Transcript: {audio_result['transcript']}")
    
    if audio_result.get('keywords'):
        print(f"\n⚠️ Scam Keywords Detected:")
        for keyword in audio_result['keywords']:
            print(f"  - {keyword}")
    
    fusion_result = result.get('fusion_result')
    if fusion_result:
        print(f"\n🚨 Risk Score: {fusion_result.unified_score:.2f}")
        print(f"📊 Explanation: {fusion_result.explanation}")
        
        if fusion_result.threshold_breach:
            print("\n⚠️ ALERT: Scam call detected!")
        else:
            print("\n✅ No scam indicators found")


def demo_sms_classification(app: FinCrimeGuardian, text: str):
    """Demo: Classify SMS text."""
    print("\n" + "="*60)
    print("DEMO 3: SMS Text Classification")
    print("="*60)
    
    print(f"\n📱 SMS Text: \"{text}\"")
    
    result, _ = app.text_engine.infer(text)
    
    print(f"\n📊 Classification: {result['classification'].upper()}")
    print(f"🎯 Confidence: {result['confidence']:.2f}")
    print(f"🔢 Risk Score: {result['text_score']:.2f}")
    
    if result.get('urls'):
        print(f"\n🔗 URLs Found ({len(result['urls'])}):")
        for url_info in result['urls']:
            print(f"  - {url_info.get('url', 'N/A')}")
            if url_info.get('risk_score', 0) > 0.5:
                print(f"    ⚠️ Suspicious URL!")
    
    if result['classification'] == 'fraud':
        print("\n⚠️ ALERT: Fraudulent message detected!")
    else:
        print("\n✅ Message appears legitimate")


def main():
    """Run demo script."""
    import argparse
    
    parser = argparse.ArgumentParser(description='FinCrime Guardian Demo')
    parser.add_argument('--models-dir', type=str, default='models', help='Models directory')
    parser.add_argument('--demo-mode', action='store_true', help='Run in demo mode')
    parser.add_argument('--no-npu', action='store_true', help='Disable NPU')
    
    args = parser.parse_args()
    
    # Initialize application
    print("Initializing FinCrime Guardian...")
    app = FinCrimeGuardian(
        models_dir=args.models_dir,
        use_npu=not args.no_npu,
        demo_mode=args.demo_mode
    )
    
    print("✅ Initialization complete!")
    
    # Demo 1: Invoice Detection
    demo_image = Path("demos/sample_inputs/suspicious_invoice.jpg")
    if demo_image.exists():
        demo_invoice_detection(app, str(demo_image))
    else:
        print("\n⚠️ Demo image not found. Creating dummy image...")
        # Create dummy image for demo
        dummy_image = np.random.randint(0, 255, (800, 600, 3), dtype=np.uint8)
        cv2.imwrite(str(demo_image.parent / "dummy_invoice.jpg"), dummy_image)
        demo_invoice_detection(app, str(demo_image.parent / "dummy_invoice.jpg"))
    
    # Demo 2: Scam Call
    demo_scam_call(app)
    
    # Demo 3: SMS Classification
    scam_sms = "URGENT: Your account will be suspended. Click here to verify: https://bit.ly/verify-now"
    demo_sms_classification(app, scam_sms)
    
    legit_sms = "Hi, this is your bank. Please call us at 1-800-555-1234 if you have questions."
    demo_sms_classification(app, legit_sms)
    
    print("\n" + "="*60)
    print("Demo Complete!")
    print("="*60)


if __name__ == '__main__':
    from typing import Optional
    main()

