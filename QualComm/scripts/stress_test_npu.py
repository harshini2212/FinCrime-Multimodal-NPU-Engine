#!/usr/bin/env python3
"""
NPU Stress Test - Continuously runs inference to trigger NPU activity.
This will show NPU spikes in Task Manager when QNN provider is available.
"""

import sys
import time
import numpy as np
import cv2
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.inference.vision import VisionInferenceEngine
from src.inference.audio import AudioInferenceEngine
from src.inference.text import TextInferenceEngine
import onnxruntime as ort


def create_dummy_image(width=640, height=640):
    """Create a dummy image for testing."""
    # Create a random image with some structure
    img = np.random.randint(0, 255, (height, width, 3), dtype=np.uint8)
    # Add some edges/patterns
    cv2.rectangle(img, (100, 100), (300, 300), (255, 255, 255), 2)
    cv2.circle(img, (400, 400), 50, (128, 128, 128), -1)
    return img


def stress_test_vision(use_npu=True, duration_seconds=60, fps=10):
    """Stress test vision inference to trigger NPU."""
    print("=" * 60)
    print("Vision Inference Stress Test")
    print("=" * 60)
    
    # Check providers
    available_providers = ort.get_available_providers()
    print(f"Available providers: {available_providers}")
    
    npu_available = 'QNNExecutionProvider' in available_providers or any('QNN' in p.upper() for p in available_providers)
    
    if use_npu and not npu_available:
        print("\n[WARN] QNN provider not available - will run on CPU")
        print("       NPU activity will NOT show in Task Manager")
        print("       To enable NPU: Install Qualcomm QNN SDK")
    else:
        print(f"\n[INFO] NPU mode: {'ENABLED' if npu_available else 'DISABLED'}")
    
    # Try to load model, or use None for demo
    models_dir = project_root / "models"
    vision_model = models_dir / "yolov8n_int8.onnx"
    
    if vision_model.exists():
        print(f"[OK] Loading model: {vision_model}")
        model_path = str(vision_model)
    else:
        print(f"[INFO] Model not found: {vision_model}")
        print("       Using demo mode (will still attempt NPU if available)")
        model_path = None
    
    # Initialize engine
    print(f"\n[INFO] Initializing vision engine (use_npu={use_npu})...")
    engine = VisionInferenceEngine(
        model_path=model_path,
        use_npu=use_npu
    )
    
    # Check what provider is actually being used
    if engine.session:
        actual_providers = engine.session.get_providers()
        print(f"[OK] Active providers: {actual_providers}")
        if 'QNN' in str(actual_providers):
            print("[SUCCESS] NPU ACCELERATION ACTIVE - NPU should spike in Task Manager!")
        else:
            print("[WARN] Running on CPU - no NPU activity expected")
    else:
        print("[INFO] No model session (demo mode) - creating dummy data for stress test")
    
    # Create dummy image
    dummy_img = create_dummy_image(640, 640)
    print(f"\n[INFO] Created dummy test image: {dummy_img.shape}")
    
    # Run stress test
    print(f"\n[INFO] Starting stress test: {duration_seconds}s at {fps} FPS")
    print("       Watch Task Manager -> Performance -> NPU for activity spikes")
    print("       Press Ctrl+C to stop early\n")
    
    start_time = time.time()
    iteration = 0
    inference_times = []
    
    try:
        while time.time() - start_time < duration_seconds:
            iteration += 1
            
            # Run inference
            if engine.session:
                # Real inference
                detections, inf_time = engine.infer(dummy_img)
                inference_times.append(inf_time)
            else:
                # Demo mode - still create work to show CPU activity
                # Preprocess (this will run even without model)
                preprocessed, scale, padding = engine.preprocess(dummy_img)
                # Simulate inference time
                time.sleep(0.01)
                inference_times.append(10.0)
            
            # Print progress every second
            elapsed = time.time() - start_time
            if iteration % fps == 0:
                avg_time = np.mean(inference_times[-fps:]) if inference_times else 0
                print(f"[{elapsed:.1f}s] Iteration {iteration} | Avg inference: {avg_time:.2f}ms | "
                      f"Total: {len(inference_times)} inferences")
            
            # Maintain target FPS
            time.sleep(1.0 / fps)
            
    except KeyboardInterrupt:
        print("\n[INFO] Stopped by user")
    
    elapsed = time.time() - start_time
    
    # Summary
    print("\n" + "=" * 60)
    print("Stress Test Summary")
    print("=" * 60)
    print(f"Duration: {elapsed:.2f}s")
    print(f"Total iterations: {iteration}")
    print(f"Target FPS: {fps}")
    print(f"Actual FPS: {iteration / elapsed:.2f}")
    
    if inference_times:
        print(f"\nInference Performance:")
        print(f"  Average: {np.mean(inference_times):.2f}ms")
        print(f"  Min: {np.min(inference_times):.2f}ms")
        print(f"  Max: {np.max(inference_times):.2f}ms")
        print(f"  Std Dev: {np.std(inference_times):.2f}ms")
    
    if npu_available and engine.session:
        print(f"\n[SUCCESS] NPU stress test completed!")
        print("          Check Task Manager -> Performance -> NPU for activity")
    else:
        print(f"\n[INFO] Test completed on CPU")
        print("       To see NPU activity: Install QNN SDK and ONNX Runtime with QNN support")
    
    print()


def main():
    """Main entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(description="NPU Stress Test")
    parser.add_argument("--duration", type=int, default=60, help="Test duration in seconds (default: 60)")
    parser.add_argument("--fps", type=int, default=10, help="Target FPS (default: 10)")
    parser.add_argument("--no-npu", action="store_true", help="Disable NPU (force CPU)")
    
    args = parser.parse_args()
    
    stress_test_vision(
        use_npu=not args.no_npu,
        duration_seconds=args.duration,
        fps=args.fps
    )


if __name__ == "__main__":
    main()

