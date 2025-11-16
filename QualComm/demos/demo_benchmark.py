"""
Benchmark Script for FinCrime Guardian

Measures inference latency and throughput for all models.
Runs on both NPU (if available) and CPU for comparison.
"""

import time
import numpy as np
import cv2
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.inference.vision import VisionInferenceEngine
from src.inference.audio import AudioInferenceEngine
from src.inference.text import TextInferenceEngine
from src.fusion.fuse import RiskFusionEngine, ModalityScore


def benchmark_vision(model_path: str, use_npu: bool, num_iterations: int = 100):
    """Benchmark vision inference."""
    print(f"\n{'='*60}")
    print(f"Vision Model Benchmark ({'NPU' if use_npu else 'CPU'})")
    print(f"{'='*60}")
    
    # Initialize engine
    engine = VisionInferenceEngine(
        model_path=model_path if Path(model_path).exists() else None,
        use_npu=use_npu
    )
    
    # Create dummy frame (640x480, BGR)
    frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    
    # Warmup
    print("Warming up...")
    for _ in range(5):
        engine.infer(frame)
    
    # Benchmark
    print(f"Running {num_iterations} iterations...")
    times = []
    
    for i in range(num_iterations):
        detections, inference_time = engine.infer(frame)
        times.append(inference_time)
        
        if (i + 1) % 20 == 0:
            print(f"  Iteration {i + 1}/{num_iterations}")
    
    # Statistics
    times = np.array(times)
    mean_time = np.mean(times)
    std_time = np.std(times)
    min_time = np.min(times)
    max_time = np.max(times)
    p95_time = np.percentile(times, 95)
    p99_time = np.percentile(times, 99)
    
    print(f"\nResults:")
    print(f"  Mean:   {mean_time:.2f} ms")
    print(f"  Std:    {std_time:.2f} ms")
    print(f"  Min:    {min_time:.2f} ms")
    print(f"  Max:    {max_time:.2f} ms")
    print(f"  P95:    {p95_time:.2f} ms")
    print(f"  P99:    {p99_time:.2f} ms")
    print(f"  FPS:    {1000.0 / mean_time:.1f}")
    
    return {
        'mean': mean_time,
        'std': std_time,
        'min': min_time,
        'max': max_time,
        'p95': p95_time,
        'p99': p99_time,
        'fps': 1000.0 / mean_time
    }


def benchmark_audio(model_path: str, use_npu: bool, num_iterations: int = 50):
    """Benchmark audio inference."""
    print(f"\n{'='*60}")
    print(f"Audio Model Benchmark ({'NPU' if use_npu else 'CPU'})")
    print(f"{'='*60}")
    
    # Initialize engine
    engine = AudioInferenceEngine(
        whisper_model_path=model_path if Path(model_path).exists() else None,
        use_npu=use_npu
    )
    
    # Create dummy audio (3 seconds, 16kHz, mono)
    sample_rate = 16000
    duration = 3.0
    audio = np.random.randn(int(sample_rate * duration)).astype(np.float32)
    audio = audio / (np.abs(audio).max() + 1e-8)  # Normalize
    
    # Warmup
    print("Warming up...")
    for _ in range(3):
        engine.infer(audio)
    
    # Benchmark
    print(f"Running {num_iterations} iterations...")
    times = []
    
    for i in range(num_iterations):
        result, inference_time = engine.infer(audio)
        times.append(inference_time)
        
        if (i + 1) % 10 == 0:
            print(f"  Iteration {i + 1}/{num_iterations}")
    
    # Statistics
    times = np.array(times)
    mean_time = np.mean(times)
    std_time = np.std(times)
    
    print(f"\nResults:")
    print(f"  Mean:   {mean_time:.2f} ms")
    print(f"  Std:    {std_time:.2f} ms")
    print(f"  FPS:    {1000.0 / mean_time:.1f}")
    
    return {
        'mean': mean_time,
        'std': std_time,
        'fps': 1000.0 / mean_time
    }


def benchmark_text(model_path: str, use_npu: bool, num_iterations: int = 50):
    """Benchmark text inference."""
    print(f"\n{'='*60}")
    print(f"Text Model Benchmark ({'NPU' if use_npu else 'CPU'})")
    print(f"{'='*60}")
    
    # Initialize engine
    engine = TextInferenceEngine(
        slm_model_path=model_path if Path(model_path).exists() else None,
        use_npu=use_npu
    )
    
    # Create dummy text
    text = "This is a test message for fraud detection. Please verify your account immediately."
    
    # Warmup
    print("Warming up...")
    for _ in range(3):
        engine.infer(text)
    
    # Benchmark
    print(f"Running {num_iterations} iterations...")
    times = []
    
    for i in range(num_iterations):
        result, inference_time = engine.infer(text)
        times.append(inference_time)
        
        if (i + 1) % 10 == 0:
            print(f"  Iteration {i + 1}/{num_iterations}")
    
    # Statistics
    times = np.array(times)
    mean_time = np.mean(times)
    std_time = np.std(times)
    
    print(f"\nResults:")
    print(f"  Mean:   {mean_time:.2f} ms")
    print(f"  Std:    {std_time:.2f} ms")
    
    return {
        'mean': mean_time,
        'std': std_time
    }


def benchmark_fusion(num_iterations: int = 1000):
    """Benchmark fusion engine."""
    print(f"\n{'='*60}")
    print(f"Fusion Engine Benchmark")
    print(f"{'='*60}")
    
    engine = RiskFusionEngine()
    
    # Create dummy modality scores
    def create_scores():
        return [
            ModalityScore('vision', np.random.rand(), 0.8, {}, time.time()),
            ModalityScore('ocr_url', np.random.rand(), 0.7, {}, time.time()),
            ModalityScore('audio', np.random.rand(), 0.6, {}, time.time()),
            ModalityScore('text', np.random.rand(), 0.8, {}, time.time())
        ]
    
    # Warmup
    print("Warming up...")
    for _ in range(10):
        engine.fuse_scores(create_scores())
    
    # Benchmark
    print(f"Running {num_iterations} iterations...")
    times = []
    
    for i in range(num_iterations):
        start = time.time()
        result = engine.fuse_scores(create_scores())
        times.append((time.time() - start) * 1000)
    
    # Statistics
    times = np.array(times)
    mean_time = np.mean(times)
    std_time = np.std(times)
    
    print(f"\nResults:")
    print(f"  Mean:   {mean_time:.4f} ms")
    print(f"  Std:    {std_time:.4f} ms")
    
    return {
        'mean': mean_time,
        'std': std_time
    }


def benchmark_end_to_end(models_dir: str, use_npu: bool, num_iterations: int = 20):
    """Benchmark end-to-end pipeline."""
    print(f"\n{'='*60}")
    print(f"End-to-End Pipeline Benchmark ({'NPU' if use_npu else 'CPU'})")
    print(f"{'='*60}")
    
    models_path = Path(models_dir)
    
    # Initialize engines
    vision_engine = VisionInferenceEngine(
        model_path=str(models_path / "yolov8n_int8.onnx") if (models_path / "yolov8n_int8.onnx").exists() else None,
        use_npu=use_npu
    )
    
    audio_engine = AudioInferenceEngine(
        whisper_model_path=str(models_path / "whisper_tiny_quant.onnx") if (models_path / "whisper_tiny_quant.onnx").exists() else None,
        use_npu=use_npu
    )
    
    text_engine = TextInferenceEngine(
        slm_model_path=str(models_path / "slm_small.onnx") if (models_path / "slm_small.onnx").exists() else None,
        use_npu=use_npu
    )
    
    fusion_engine = RiskFusionEngine()
    
    # Create dummy inputs
    frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    audio = np.random.randn(48000).astype(np.float32) / 10.0
    text = "This is a test message for fraud detection."
    
    # Warmup
    print("Warming up...")
    for _ in range(2):
        vision_engine.infer(frame)
        audio_engine.infer(audio)
        text_engine.infer(text)
    
    # Benchmark
    print(f"Running {num_iterations} iterations...")
    times = []
    
    for i in range(num_iterations):
        start = time.time()
        
        # Vision
        detections, _ = vision_engine.infer(frame)
        
        # Audio
        audio_result, _ = audio_engine.infer(audio)
        
        # Text
        text_result, _ = text_engine.infer(text)
        
        # Fusion (mock)
        modality_scores = [
            ModalityScore('vision', 0.5, 0.8, {}, time.time()),
            ModalityScore('audio', 0.4, 0.7, {}, time.time()),
            ModalityScore('text', 0.6, 0.8, {}, time.time())
        ]
        fusion_result = fusion_engine.fuse_scores(modality_scores)
        
        times.append((time.time() - start) * 1000)
        
        if (i + 1) % 5 == 0:
            print(f"  Iteration {i + 1}/{num_iterations}")
    
    # Statistics
    times = np.array(times)
    mean_time = np.mean(times)
    std_time = np.std(times)
    
    print(f"\nResults:")
    print(f"  Mean:   {mean_time:.2f} ms")
    print(f"  Std:    {std_time:.2f} ms")
    print(f"  FPS:    {1000.0 / mean_time:.1f}")
    
    return {
        'mean': mean_time,
        'std': std_time,
        'fps': 1000.0 / mean_time
    }


def main():
    """Run all benchmarks."""
    import argparse
    
    parser = argparse.ArgumentParser(description='FinCrime Guardian Benchmarks')
    parser.add_argument('--models-dir', type=str, default='models', help='Models directory')
    parser.add_argument('--no-npu', action='store_true', help='Disable NPU (CPU only)')
    parser.add_argument('--iterations', type=int, default=100, help='Number of iterations per benchmark')
    
    args = parser.parse_args()
    
    models_dir = Path(args.models_dir)
    use_npu = not args.no_npu
    
    print("="*60)
    print("FinCrime Guardian - Performance Benchmarks")
    print("="*60)
    
    results = {}
    
    # Vision benchmark
    vision_model = models_dir / "yolov8n_int8.onnx"
    results['vision'] = benchmark_vision(
        str(vision_model) if vision_model.exists() else None,
        use_npu,
        args.iterations
    )
    
    # Audio benchmark
    audio_model = models_dir / "whisper_tiny_quant.onnx"
    results['audio'] = benchmark_audio(
        str(audio_model) if audio_model.exists() else None,
        use_npu,
        args.iterations // 2
    )
    
    # Text benchmark
    text_model = models_dir / "slm_small.onnx"
    results['text'] = benchmark_text(
        str(text_model) if text_model.exists() else None,
        use_npu,
        args.iterations // 2
    )
    
    # Fusion benchmark
    results['fusion'] = benchmark_fusion(1000)
    
    # End-to-end benchmark
    results['end_to_end'] = benchmark_end_to_end(
        str(models_dir),
        use_npu,
        args.iterations // 5
    )
    
    # Summary
    print(f"\n{'='*60}")
    print("Summary")
    print(f"{'='*60}")
    print(f"{'Model':<20} {'Mean (ms)':<15} {'Std (ms)':<15}")
    print("-" * 60)
    for name, result in results.items():
        mean = result.get('mean', 0)
        std = result.get('std', 0)
        print(f"{name:<20} {mean:<15.2f} {std:<15.2f}")
    
    print("\nBenchmarks complete!")


if __name__ == '__main__':
    main()

