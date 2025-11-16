# NPU Activity Guide - When Does NPU Spike?

## Current Status

**NPU is NOT currently active** because:
- ❌ QNNExecutionProvider is not available in ONNX Runtime
- ❌ Qualcomm QNN SDK is not installed

**However, the code is fully NPU-ready** and will automatically use NPU once QNN SDK is installed.

## When NPU Spikes Occur

NPU activity spikes in Task Manager when:

1. **Real inference is running** - Not mock/demo mode
2. **Models are loaded** - ONNX models must be present in `models/` directory
3. **QNN provider is available** - ONNX Runtime must have QNN support
4. **Continuous inference** - Multiple inferences per second (10+ FPS)

## How to See NPU Activity

### Option 1: Use the Stress Test Script (Recommended)

```bash
# Run continuous inference for 60 seconds at 10 FPS
python scripts/stress_test_npu.py --duration 60 --fps 10

# Watch Task Manager → Performance → NPU for spikes
```

### Option 2: Use the Dashboard NPU Monitor

1. Open the dashboard: `streamlit run app/ui/dashboard.py`
2. Navigate to **🚀 NPU Monitor** page
3. Click **▶️ Run Quick Inference Test**
4. Check Task Manager → Performance → NPU

### Option 3: Run Real-Time Detection

1. Open the dashboard
2. Navigate to **🎥 Real-Time Detection**
3. Start camera capture
4. NPU will spike during continuous frame processing

## What Happens During Demo

**Current behavior (without QNN SDK):**
- Code checks for NPU availability
- Falls back to CPU gracefully
- Shows clear messages about provider status
- All functionality works on CPU

**When QNN SDK is installed:**
- Code automatically detects QNN provider
- Prioritizes NPU over CPU
- Shows "🚀 NPU ACCELERATION ACTIVE" messages
- NPU spikes appear in Task Manager during inference

## Verification Steps

1. **Check NPU availability:**
   ```bash
   python scripts/check_npu_status.py
   ```

2. **Check what providers are active:**
   ```python
   import onnxruntime as ort
   print(ort.get_available_providers())
   ```

3. **Monitor Task Manager:**
   - Open Task Manager (Ctrl+Shift+Esc)
   - Go to Performance tab
   - Look for NPU section
   - Run stress test and watch for spikes

## Expected NPU Activity Patterns

**During stress test:**
- NPU utilization: 20-80% (depending on model complexity)
- Spikes occur every ~100ms (at 10 FPS)
- Sustained activity during continuous inference

**During real-time detection:**
- NPU utilization: 10-50% (depending on frame rate)
- Periodic spikes as frames are processed
- Lower utilization when idle

## Troubleshooting

**No NPU activity in Task Manager:**
1. ✅ Check if QNN SDK is installed: `python scripts/check_npu_status.py`
2. ✅ Verify models exist: `ls models/`
3. ✅ Check ONNX Runtime providers: Should include `QNNExecutionProvider`
4. ✅ Ensure stress test is running: `python scripts/stress_test_npu.py`

**NPU shows but no activity:**
- Models may not be loaded (check console output)
- Inference may be running on CPU (check provider messages)
- Stress test may not be running continuously

## For Hackathon Demo

**Current setup is fine for demo:**
- Code is NPU-ready and will use it automatically when available
- Clear messages show provider status
- All functionality works on CPU
- Can demonstrate NPU architecture even without QNN SDK

**To show actual NPU activity:**
- Install Qualcomm QNN SDK
- Install ONNX Runtime with QNN support
- Run stress test: `python scripts/stress_test_npu.py`
- Show Task Manager NPU spikes

