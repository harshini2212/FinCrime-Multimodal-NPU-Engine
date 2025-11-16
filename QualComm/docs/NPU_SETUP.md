# NPU Setup Guide - Enabling Qualcomm NPU Acceleration

## Current Status

Your ONNX Runtime installation shows:
```
Available providers: ['AzureExecutionProvider', 'CPUExecutionProvider']
```

**QNNExecutionProvider is NOT available** - this means NPU acceleration is not currently enabled.

## How to Enable NPU

### Option 1: Install ONNX Runtime with QNN Support (Recommended)

1. **Install Qualcomm QNN SDK**
   - Download from: https://developer.qualcomm.com/docs/qnn/
   - Follow installation instructions for Windows on Snapdragon

2. **Install ONNX Runtime with QNN Provider**
   ```bash
   # Uninstall current onnxruntime
   pip uninstall onnxruntime
   
   # Install ONNX Runtime with QNN support
   # (Follow Qualcomm's specific installation instructions)
   ```

3. **Verify Installation**
   ```bash
   python -c "import onnxruntime as ort; print(ort.get_available_providers())"
   ```
   Should show: `['QNNExecutionProvider', 'CPUExecutionProvider', ...]`

### Option 2: Use Qualcomm AI Hub for Model Deployment

Qualcomm AI Hub automatically handles NPU optimization:

```bash
# Setup models via AI Hub (they'll be NPU-optimized)
python scripts/setup_models_aihub.py
```

The models downloaded from AI Hub are already optimized for NPU and will use it when QNN provider is available.

## Current Behavior

With the current setup:
- ✅ Code is **configured to use NPU** when available
- ✅ Falls back gracefully to CPU if NPU not available
- ⚠️ Currently running on **CPU only** (QNN provider not installed)

## Verification

When NPU is working, you'll see:
```
✓ Attempting to use Qualcomm NPU (QNNExecutionProvider)
✓ Model loaded from models/yolov8n_int8.onnx
✓ Active providers: ['QNNExecutionProvider', 'CPUExecutionProvider']
  🚀 NPU ACCELERATION ACTIVE
```

## For Hackathon Demo

**Current state is fine for demo** - the code is NPU-ready and will automatically use NPU when available. For the presentation, you can:

1. **Show the code is NPU-ready**: Point to `src/inference/vision.py` lines 48-60 showing QNN provider configuration
2. **Explain the architecture**: The system is designed for NPU, just needs QNN SDK installation
3. **Show AI Hub integration**: Demonstrate how models are optimized for NPU via AI Hub

The system will work on CPU for the demo, but the architecture is fully NPU-capable.

