# Qualcomm AI Hub - Quick Start for FinCrime Guardian

Get up and running with AI Hub in 5 minutes!

## Step 1: Install AI Hub (30 seconds)

```bash
pip install qai-hub
```

## Step 2: Get API Token (1 minute)

1. Visit: https://app.aihub.qualcomm.com
2. Sign in with your Qualcomm ID
3. Navigate to: **Settings → API Token**
4. Copy your API token

## Step 3: Configure (30 seconds)

```bash
qai-hub configure --api_token YOUR_TOKEN
```

Verify:
```bash
qai-hub list-devices
```

Should show available devices.

## Step 4: Setup Models (2-3 minutes)

Run our automated setup script:

```bash
python scripts/setup_models_aihub.py
```

This will:
- ✅ Load PyTorch models (YOLOv8, Whisper, SLM)
- ✅ Compile and optimize for NPU (INT8)
- ✅ Profile on cloud-hosted devices
- ✅ Download optimized ONNX models to `models/`

**Options:**
```bash
# Skip specific models
python scripts/setup_models_aihub.py --skip-yolo
python scripts/setup_models_aihub.py --skip-whisper

# Choose SLM type
python scripts/setup_models_aihub.py --slm-type gemma  # or phi3

# Custom output directory
python scripts/setup_models_aihub.py --output-dir my_models
```

## Step 5: Run FinCrime Guardian (30 seconds)

```bash
# Use AI Hub optimized models
python app/main.py --models-dir models
```

That's it! You're ready to detect fraud with NPU-accelerated models! 🚀

## Troubleshooting

### Token Issues
```bash
# Reconfigure
qai-hub configure --api_token YOUR_TOKEN
```

### Model Setup Fails
```bash
# Check dependencies
pip install ultralytics openai-whisper transformers

# Or use demo mode
python app/main.py --demo-mode
```

### Device Not Available
```bash
# List available devices
qai-hub list-devices

# Use different device
python scripts/setup_models_aihub.py --device "Samsung Galaxy S24 (Family)"
```

## Next Steps

- **Full Guide**: See [AI Hub Integration Guide](AIHUB_INTEGRATION.md)
- **Manual Setup**: See [README](../README.md)
- **Benchmarks**: Run `python demos/demo_benchmark.py`

## Benefits of AI Hub

✅ **Automatic Optimization**: Models optimized for NPU automatically  
✅ **Cloud Testing**: Test on real devices without hardware  
✅ **Easy Deployment**: Download optimized models instantly  
✅ **Performance Profiling**: See latency/memory before deployment  
✅ **100+ Pre-Built Models**: Ready-to-use optimized models  

---

**Questions?** See [AI Hub Integration Guide](AIHUB_INTEGRATION.md) for detailed documentation.

