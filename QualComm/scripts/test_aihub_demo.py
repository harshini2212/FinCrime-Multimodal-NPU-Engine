"""
Demo Script: Testing AI Hub Integration

This script demonstrates how AI Hub integration works
and shows what happens when you configure it.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

print("="*70)
print("FinCrime Guardian - AI Hub Integration Demo")
print("="*70)

# Test 1: Check if qai-hub is installed
print("\n[1/5] Checking qai-hub installation...")
try:
    import qai_hub as hub
    print("✓ qai-hub is installed")
    print(f"  Version: {hub.__version__ if hasattr(hub, '__version__') else 'unknown'}")
except ImportError:
    print("✗ qai-hub not installed")
    print("  Install with: pip install qai-hub")
    sys.exit(1)

# Test 2: Check configuration
print("\n[2/5] Checking AI Hub configuration...")
try:
    from src.utils.aihub import check_aihub_configured, AIHubManager
    
    if check_aihub_configured():
        print("✓ Qualcomm AI Hub is configured!")
        
        # Try to list devices
        print("\n  Attempting to list available devices...")
        try:
            manager = AIHubManager()
            devices = manager.list_available_devices()
            
            if devices:
                print(f"  ✓ Found {len(devices)} available device(s):")
                for i, device in enumerate(devices[:5], 1):  # Show first 5
                    print(f"    {i}. {device}")
            else:
                print("  ⚠ No devices found (may need API token)")
        except Exception as e:
            print(f"  ⚠ Error listing devices: {e}")
    else:
        print("✗ Qualcomm AI Hub not configured")
        print("\n  To configure:")
        print("  1. Get API token from: https://app.aihub.qualcomm.com")
        print("     Navigate to: Settings → API Token")
        print("  2. Configure with:")
        print("     qai-hub configure --api_token YOUR_TOKEN")
        print("  3. Or pass token directly to scripts:")
        print("     python scripts/setup_models_aihub.py --api-token YOUR_TOKEN")
        
except Exception as e:
    print(f"✗ Error checking configuration: {e}")

# Test 3: Show what setup script will do
print("\n[3/5] What the setup script will do...")
print("""
  When you run: python scripts/setup_models_aihub.py
  
  It will:
  1. ✓ Load PyTorch models (YOLOv8, Whisper, SLM)
  2. ✓ Compile models for NPU (INT8 quantized)
  3. ✓ Profile models on cloud-hosted Snapdragon devices
  4. ✓ Download optimized ONNX models to models/ directory
  
  Estimated time: 5-15 minutes (depends on model sizes)
""")

# Test 4: Show project structure
print("\n[4/5] Project structure...")
project_root = Path(__file__).parent.parent
print(f"\n  Project root: {project_root}")
print("\n  Key directories:")
print(f"    ✓ src/utils/aihub.py          - AI Hub integration module")
print(f"    ✓ scripts/setup_models_aihub.py - Automated model setup")
print(f"    ✓ models/                      - Optimized models (will be created)")
print(f"    ✓ docs/AIHUB_INTEGRATION.md    - Full integration guide")

# Test 5: Show usage examples
print("\n[5/5] Usage examples...")
print("""
  # Option 1: Automated setup (easiest)
  python scripts/setup_models_aihub.py
  
  # Option 2: Setup with options
  python scripts/setup_models_aihub.py --slm-type gemma --output-dir my_models
  
  # Option 3: Use programmatically
  from src.utils.aihub import AIHubManager
  manager = AIHubManager(api_token="YOUR_TOKEN")
  # ... use manager to compile/profiles/download models
  
  # Option 4: Run FinCrime Guardian with optimized models
  python app/main.py --models-dir models
""")

print("\n" + "="*70)
print("Next Steps:")
print("="*70)
print("""
1. Configure AI Hub (if not already done):
   qai-hub configure --api_token YOUR_TOKEN

2. Run model setup:
   python scripts/setup_models_aihub.py

3. Once models are downloaded, run FinCrime Guardian:
   python app/main.py --models-dir models

4. For more details, see:
   - docs/AIHUB_QUICK_START.md (5-minute guide)
   - docs/AIHUB_INTEGRATION.md (full guide)
""")

print("="*70)
print("Demo complete! ✓")
print("="*70)

