"""
Setup Script for FinCrime Guardian Models via Qualcomm AI Hub

This script downloads, optimizes, and prepares all required models using Qualcomm AI Hub.
"""

import sys
import os
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils.aihub import AIHubManager, check_aihub_configured
import torch


def setup_yolov8(manager: AIHubManager, output_dir: str = "models"):
    """Setup YOLOv8-N model via AI Hub."""
    print("\n" + "="*60)
    print("Setting up YOLOv8-N (Object Detection)")
    print("="*60)
    
    try:
        from ultralytics import YOLO
    except ImportError:
        print("Error: ultralytics not installed")
        print("Install with: pip install ultralytics")
        return None
    
    # Load YOLOv8-N
    print("Loading YOLOv8-N...")
    model = YOLO('yolov8n.pt')  # Nano version
    
    # Get PyTorch model
    torch_model = model.model
    torch_model.eval()
    
    # Input shape: (batch, channels, height, width)
    input_shape = (1, 3, 640, 640)
    input_name = "images"
    
    # Optimize and deploy
    model_path = manager.optimize_and_deploy_pytorch_model(
        torch_model=torch_model,
        model_name="yolov8n_int8",
        input_shape=input_shape,
        input_name=input_name,
        output_dir=output_dir,
        target_runtime="ONNX_RUNTIME",
        compute_unit="NPU",
        profile=True
    )
    
    return model_path


def setup_whisper(manager: AIHubManager, output_dir: str = "models"):
    """Setup Whisper-tiny model via AI Hub."""
    print("\n" + "="*60)
    print("Setting up Whisper-tiny (Audio Transcription)")
    print("="*60)
    
    try:
        import whisper
    except ImportError:
        print("Error: openai-whisper not installed")
        print("Install with: pip install openai-whisper")
        return None
    
    # Load Whisper-tiny
    print("Loading Whisper-tiny...")
    model = whisper.load_model("tiny")
    torch_model = model
    
    # Input shape: (batch, channels, mel_spectrogram_length)
    # Whisper uses mel-spectrogram as input
    input_shape = (1, 80, 3000)  # Approximate shape
    input_name = "mel"
    
    # Optimize and deploy
    model_path = manager.optimize_and_deploy_pytorch_model(
        torch_model=torch_model,
        model_name="whisper_tiny_quant",
        input_shape=input_shape,
        input_name=input_name,
        output_dir=output_dir,
        target_runtime="ONNX_RUNTIME",
        compute_unit="NPU",
        profile=True
    )
    
    return model_path


def setup_slm(manager: AIHubManager, output_dir: str = "models", model_type: str = "gemma"):
    """Setup Small LLM (Gemma or Phi-3) via AI Hub."""
    print("\n" + "="*60)
    print(f"Setting up Small LLM ({model_type.upper()})")
    print("="*60)
    
    try:
        from transformers import AutoModel, AutoTokenizer
    except ImportError:
        print("Error: transformers not installed")
        print("Install with: pip install transformers")
        return None
    
    # Load model based on type
    if model_type.lower() == "gemma":
        model_name = "google/gemma-2-2b-it"  # Gemma 2B Instruct
    elif model_type.lower() == "phi3":
        model_name = "microsoft/Phi-3-mini-4k-instruct"  # Phi-3 Mini
    else:
        print(f"Unknown model type: {model_type}")
        return None
    
    print(f"Loading {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    model.eval()
    
    # Input shape: (batch, sequence_length)
    input_shape = (1, 512)  # Max sequence length
    input_name = "input_ids"
    
    # Optimize and deploy
    model_path = manager.optimize_and_deploy_pytorch_model(
        torch_model=model,
        model_name=f"slm_{model_type}_small",
        input_shape=input_shape,
        input_name=input_name,
        output_dir=output_dir,
        target_runtime="ONNX_RUNTIME",
        compute_unit="NPU",
        profile=True
    )
    
    return model_path


def setup_from_prebuilt(manager: AIHubManager, output_dir: str = "models"):
    """Setup models using pre-built AI Hub Models (if available)."""
    print("\n" + "="*60)
    print("Setting up models from Qualcomm AI Hub Models")
    print("="*60)
    
    # Note: This would use qai-hub-models package
    # Example models to check:
    models_to_check = [
        "yolov8",  # If available in AI Hub Models
        "whisper",  # If available in AI Hub Models
        "gemma",  # If available in AI Hub Models
    ]
    
    print("Note: Pre-built models from AI Hub Models can be installed via:")
    print("  pip install qai-hub-models[model_name]")
    print("  python -m qai_hub_models.models.model_name.export")
    
    return None


def main():
    """Main setup function."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Setup FinCrime Guardian models via Qualcomm AI Hub"
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default='models',
        help='Output directory for models (default: models)'
    )
    parser.add_argument(
        '--device',
        type=str,
        default=None,
        help='Target device (default: Windows on Snapdragon)'
    )
    parser.add_argument(
        '--slm-type',
        type=str,
        default='gemma',
        choices=['gemma', 'phi3'],
        help='Small LLM type (default: gemma)'
    )
    parser.add_argument(
        '--skip-yolo',
        action='store_true',
        help='Skip YOLOv8 setup'
    )
    parser.add_argument(
        '--skip-whisper',
        action='store_true',
        help='Skip Whisper setup'
    )
    parser.add_argument(
        '--skip-slm',
        action='store_true',
        help='Skip SLM setup'
    )
    parser.add_argument(
        '--api-token',
        type=str,
        default=None,
        help='Qualcomm AI Hub API token (if not configured)'
    )
    
    args = parser.parse_args()
    
    print("="*60)
    print("FinCrime Guardian - Model Setup via Qualcomm AI Hub")
    print("="*60)
    
    # Check AI Hub configuration
    if not check_aihub_configured() and not args.api_token:
        print("\n✗ Qualcomm AI Hub not configured")
        print("\nPlease configure AI Hub first:")
        print("  1. Get API token from: https://app.aihub.qualcomm.com → Settings → API Token")
        print("  2. Configure with: qai-hub configure --api_token YOUR_TOKEN")
        print("  3. Or pass --api-token YOUR_TOKEN to this script")
        sys.exit(1)
    
    # Initialize manager
    manager = AIHubManager(api_token=args.api_token)
    
    # List available devices
    devices = manager.list_available_devices()
    print(f"\nAvailable devices: {len(devices)}")
    if devices:
        print("  - " + "\n  - ".join(devices[:3]))
    
    # Target device
    target_device = args.device or manager.default_device
    print(f"\nTarget device: {target_device}")
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {output_dir.absolute()}")
    
    # Setup models
    results = {}
    
    # YOLOv8
    if not args.skip_yolo:
        try:
            results['yolo'] = setup_yolov8(manager, str(output_dir))
        except Exception as e:
            print(f"Error setting up YOLOv8: {e}")
            results['yolo'] = None
    else:
        print("\nSkipping YOLOv8 setup")
        results['yolo'] = None
    
    # Whisper
    if not args.skip_whisper:
        try:
            results['whisper'] = setup_whisper(manager, str(output_dir))
        except Exception as e:
            print(f"Error setting up Whisper: {e}")
            results['whisper'] = None
    else:
        print("\nSkipping Whisper setup")
        results['whisper'] = None
    
    # SLM
    if not args.skip_slm:
        try:
            results['slm'] = setup_slm(manager, str(output_dir), args.slm_type)
        except Exception as e:
            print(f"Error setting up SLM: {e}")
            results['slm'] = None
    else:
        print("\nSkipping SLM setup")
        results['slm'] = None
    
    # Summary
    print("\n" + "="*60)
    print("Setup Summary")
    print("="*60)
    
    for name, path in results.items():
        if path:
            print(f"✓ {name.upper()}: {path}")
        else:
            print(f"✗ {name.upper()}: Failed or skipped")
    
    print("\nSetup complete!")
    print(f"\nModels saved to: {output_dir.absolute()}")
    print("\nYou can now run FinCrime Guardian with:")
    print(f"  python app/main.py --models-dir {output_dir}")


if __name__ == "__main__":
    main()

