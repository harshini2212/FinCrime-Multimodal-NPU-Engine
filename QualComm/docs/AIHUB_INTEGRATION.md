# Qualcomm AI Hub Integration Guide

This guide explains how to use Qualcomm AI Hub to optimize, deploy, and run models for FinCrime Guardian.

## Overview

Qualcomm AI Hub provides:
- **Model Optimization**: Automatic conversion from PyTorch/ONNX to optimized formats (ONNX Runtime, TensorFlow Lite, Qualcomm AI Runtime)
- **Cloud-Hosted Devices**: Test models on real Qualcomm devices without physical hardware
- **100+ Pre-Built Models**: Ready-to-deploy models optimized for Snapdragon platforms
- **Easy Deployment**: Download optimized models for local deployment

## Quick Start

### 1. Install Qualcomm AI Hub

```bash
pip install qai-hub
```

### 2. Configure API Token

1. Sign in to [Qualcomm AI Hub](https://app.aihub.qualcomm.com)
2. Navigate to: **[Your Qualcomm ID] → Settings → API Token**
3. Copy your API token

Configure via command line:
```bash
qai-hub configure --api_token YOUR_API_TOKEN
```

Or pass directly to scripts:
```bash
python scripts/setup_models_aihub.py --api-token YOUR_API_TOKEN
```

### 3. Verify Configuration

```bash
# Check available devices
qai-hub list-devices

# Or use our utility
python src/utils/aihub.py
```

## Using AI Hub with FinCrime Guardian

### Option 1: Automated Setup Script (Recommended)

Use our setup script to automatically download and optimize all models:

```bash
# Setup all models
python scripts/setup_models_aihub.py

# Setup specific models
python scripts/setup_models_aihub.py --skip-yolo  # Skip YOLOv8
python scripts/setup_models_aihub.py --skip-whisper  # Skip Whisper
python scripts/setup_models_aihub.py --skip-slm  # Skip SLM

# Specify target device
python scripts/setup_models_aihub.py --device "Samsung Galaxy S24 (Family)"

# Choose SLM type
python scripts/setup_models_aihub.py --slm-type gemma  # or phi3

# Custom output directory
python scripts/setup_models_aihub.py --output-dir my_models
```

This script will:
1. Load PyTorch models (YOLOv8, Whisper, SLM)
2. Compile and optimize for NPU via AI Hub
3. Profile models on cloud-hosted devices
4. Download optimized ONNX models to `models/` directory

### Option 2: Manual Model Setup

Use the `AIHubManager` class directly:

```python
from src.utils.aihub import AIHubManager
import torch

# Initialize manager
manager = AIHubManager(api_token="YOUR_TOKEN")

# Compile PyTorch model
torch_model = your_pytorch_model
compiled_model = manager.compile_model(
    model=torch_model,
    model_name="my_model",
    input_specs={"input": (1, 3, 224, 224)},
    target_runtime="ONNX_RUNTIME",
    compute_unit="NPU"
)

# Profile model
profile_results = manager.profile_model(
    model=compiled_model,
    model_name="my_model"
)

# Download optimized model
model_path = manager.download_model(
    model=compiled_model,
    output_path="models",
    model_name="my_model_optimized"
)
```

### Option 3: Using Pre-Built AI Hub Models

Qualcomm AI Hub Models provides 100+ pre-optimized models. Check available models:

```bash
# Install AI Hub Models package
pip install qai-hub-models

# List available models
python -m qai_hub_models.list_models

# Export specific model (if available)
python -m qai_hub_models.models.yolov8.export  # Example
```

## Model Deployment Options

### Target Runtimes

- **ONNX_RUNTIME**: Recommended for Windows on Snapdragon (with QNN provider)
- **TFLITE**: Alternative runtime
- **QNN**: Qualcomm AI Runtime (requires QNN SDK)

### Compute Units

- **NPU**: Neural Processing Unit (recommended for AI workloads)
- **GPU**: Graphics Processing Unit
- **CPU**: Central Processing Unit (fallback)

### Example: Optimize for NPU with ONNX Runtime

```python
from src.utils.aihub import AIHubManager

manager = AIHubManager()

# Optimize for NPU
compiled_model = manager.compile_model(
    model=your_model,
    model_name="optimized_model",
    input_specs={"input": (1, 3, 640, 640)},
    target_runtime="ONNX_RUNTIME",
    compute_unit="NPU"
)
```

## Running Inference on Hosted Devices

Test models on cloud-hosted Qualcomm devices before local deployment:

```python
from src.utils.aihub import AIHubManager
import numpy as np

manager = AIHubManager()

# Prepare input data
input_data = {
    "image": [np.random.randn(1, 3, 224, 224).astype(np.float32)]
}

# Run inference on hosted device
outputs = manager.run_inference(
    model=compiled_model,
    inputs=input_data,
    device="Windows on Snapdragon (Family)"
)

print(f"Output: {outputs}")
```

## Available Devices

List available devices:

```python
from src.utils.aihub import AIHubManager

manager = AIHubManager()
devices = manager.list_available_devices()

for device in devices:
    print(device)
```

Common devices:
- **Windows on Snapdragon (Family)**: For Snapdragon laptops
- **Samsung Galaxy S24 (Family)**: For mobile devices
- **Snapdragon (Family)**: Generic Snapdragon devices

## Workflow Example: Complete Model Setup

```python
from src.utils.aihub import AIHubManager
import torch
from ultralytics import YOLO

# 1. Initialize manager
manager = AIHubManager(api_token="YOUR_TOKEN")

# 2. Load PyTorch model
yolo_model = YOLO('yolov8n.pt')
torch_model = yolo_model.model
torch_model.eval()

# 3. Complete optimization workflow
model_path = manager.optimize_and_deploy_pytorch_model(
    torch_model=torch_model,
    model_name="yolov8n_int8",
    input_shape=(1, 3, 640, 640),
    input_name="images",
    output_dir="models",
    target_runtime="ONNX_RUNTIME",
    compute_unit="NPU",
    profile=True  # Profile on hosted device
)

print(f"Optimized model saved to: {model_path}")
```

## Integration with FinCrime Guardian

Once models are downloaded, use them normally:

```bash
# Run with AI Hub optimized models
python app/main.py --models-dir models
```

The application automatically detects and uses optimized ONNX models with NPU acceleration.

## Troubleshooting

### API Token Issues

```bash
# Check if configured
qai-hub list-devices

# Reconfigure if needed
qai-hub configure --api_token YOUR_NEW_TOKEN
```

### Model Compilation Errors

- Ensure model is traceable (PyTorch) or valid ONNX
- Check input_specs match model inputs
- Verify target device is available

### Device Availability

```python
# Check available devices
from src.utils.aihub import AIHubManager
manager = AIHubManager()
devices = manager.list_available_devices()
print(devices)
```

If "Windows on Snapdragon (Family)" is not available, try:
- "Snapdragon (Family)" (generic)
- "Samsung Galaxy S24 (Family)" (mobile)
- Other available devices

## Best Practices

1. **Profile Before Download**: Use `profile=True` to check performance
2. **Use NPU**: Set `compute_unit="NPU"` for best AI performance
3. **ONNX Runtime**: Use `target_runtime="ONNX_RUNTIME"` for Windows on Snapdragon
4. **Batch Size**: Start with batch size 1 for real-time inference
5. **Quantization**: Models are automatically quantized (INT8) for NPU

## Resources

- **Qualcomm AI Hub**: https://app.aihub.qualcomm.com
- **AI Hub Documentation**: https://app.aihub.qualcomm.com/docs
- **AI Hub Models**: https://github.com/quic/ai-hub-models
- **Hugging Face**: https://huggingface.co/qualcomm

## Example: Full Setup Workflow

```bash
# 1. Install dependencies
pip install qai-hub qai-hub-models

# 2. Configure API token
qai-hub configure --api_token YOUR_TOKEN

# 3. Setup all models via script
python scripts/setup_models_aihub.py

# 4. Verify models downloaded
ls models/
# Should show: yolov8n_int8.onnx, whisper_tiny_quant.onnx, slm_gemma_small.onnx

# 5. Run FinCrime Guardian
python app/main.py --models-dir models
```

---

**Now you can leverage Qualcomm AI Hub to optimize and deploy models for FinCrime Guardian!** 🚀

