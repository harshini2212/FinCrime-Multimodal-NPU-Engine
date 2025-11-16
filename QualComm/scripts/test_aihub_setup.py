"""
Test Script for Qualcomm AI Hub Setup

Verifies AI Hub configuration and tests basic functionality.
"""

import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))


def test_aihub_installation():
    """Test if qai-hub is installed."""
    print("="*60)
    print("Test 1: Checking AI Hub Installation")
    print("="*60)
    
    try:
        import qai_hub as hub
        print("✓ qai-hub is installed")
        print(f"  Version: {hub.__version__ if hasattr(hub, '__version__') else 'Unknown'}")
        return True
    except ImportError:
        print("✗ qai-hub is NOT installed")
        print("\n  Please install with:")
        print("    pip install qai-hub")
        return False


def test_aihub_configuration():
    """Test if AI Hub is configured."""
    print("\n" + "="*60)
    print("Test 2: Checking AI Hub Configuration")
    print("="*60)
    
    try:
        import qai_hub as hub
        devices = hub.list_devices()
        
        if devices:
            print("✓ AI Hub is configured")
            print(f"  Available devices: {len(devices)}")
            print("\n  Sample devices:")
            for device in devices[:5]:  # Show first 5
                print(f"    - {device}")
            return True, devices
        else:
            print("⚠ AI Hub is configured but no devices found")
            return True, []
    except Exception as e:
        print("✗ AI Hub is NOT configured")
        print(f"\n  Error: {e}")
        print("\n  Please configure with:")
        print("    1. Get API token from: https://app.aihub.qualcomm.com → Settings → API Token")
        print("    2. Run: qai-hub configure --api_token YOUR_TOKEN")
        return False, []


def test_aihub_manager():
    """Test AI Hub Manager."""
    print("\n" + "="*60)
    print("Test 3: Testing AI Hub Manager")
    print("="*60)
    
    try:
        from src.utils.aihub import AIHubManager, check_aihub_configured
        
        if not check_aihub_configured():
            print("✗ AI Hub not configured - skipping manager test")
            return False
        
        manager = AIHubManager()
        print("✓ AIHubManager initialized successfully")
        print(f"  Default device: {manager.default_device}")
        
        # Test device listing
        devices = manager.list_available_devices()
        print(f"  Available devices: {len(devices)}")
        
        return True
    except ImportError as e:
        print(f"✗ Error importing AIHubManager: {e}")
        return False
    except Exception as e:
        print(f"✗ Error testing AIHubManager: {e}")
        return False


def test_model_directories():
    """Test if model directories exist."""
    print("\n" + "="*60)
    print("Test 4: Checking Model Directories")
    print("="*60)
    
    models_dir = Path("models")
    models_dir.mkdir(exist_ok=True)
    
    print(f"✓ Models directory: {models_dir.absolute()}")
    
    # Check for existing models
    model_files = list(models_dir.glob("*.onnx"))
    
    if model_files:
        print(f"\n  Found {len(model_files)} ONNX model(s):")
        for model_file in model_files:
            size_mb = model_file.stat().st_size / (1024 * 1024)
            print(f"    - {model_file.name} ({size_mb:.2f} MB)")
    else:
        print("\n  No ONNX models found yet")
        print("  Run: python scripts/setup_models_aihub.py")
    
    return True


def test_dependencies():
    """Test if required dependencies are installed."""
    print("\n" + "="*60)
    print("Test 5: Checking Dependencies")
    print("="*60)
    
    dependencies = {
        'numpy': 'numpy',
        'cv2': 'opencv-python',
        'onnxruntime': 'onnxruntime',
        'pyaudio': 'pyaudio',
        'transformers': 'transformers',
        'ultralytics': 'ultralytics',
        'whisper': 'openai-whisper',
    }
    
    missing = []
    installed = []
    
    for module_name, package_name in dependencies.items():
        try:
            __import__(module_name)
            installed.append(package_name)
            print(f"✓ {package_name}")
        except ImportError:
            missing.append(package_name)
            print(f"✗ {package_name} (missing)")
    
    if missing:
        print(f"\n  Missing dependencies: {', '.join(missing)}")
        print("  Install with: pip install " + " ".join(missing))
    
    return len(missing) == 0


def test_fincrime_guardian_imports():
    """Test if FinCrime Guardian modules can be imported."""
    print("\n" + "="*60)
    print("Test 6: Testing FinCrime Guardian Imports")
    print("="*60)
    
    modules_to_test = [
        'app.main',
        'src.inference.vision',
        'src.inference.audio',
        'src.inference.text',
        'src.fusion.fuse',
        'src.utils.ocr',
        'src.utils.logger',
    ]
    
    failed = []
    passed = []
    
    for module_path in modules_to_test:
        try:
            __import__(module_path)
            module_name = module_path.split('.')[-1]
            passed.append(module_name)
            print(f"✓ {module_name}")
        except Exception as e:
            module_name = module_path.split('.')[-1]
            failed.append((module_name, str(e)))
            print(f"✗ {module_name}: {e}")
    
    if failed:
        print(f"\n  Failed imports: {len(failed)}")
        for name, error in failed:
            print(f"    - {name}: {error}")
    
    return len(failed) == 0


def show_summary(results):
    """Show test summary."""
    print("\n" + "="*60)
    print("Test Summary")
    print("="*60)
    
    total = len(results)
    passed = sum(1 for r in results if r)
    
    print(f"Total tests: {total}")
    print(f"Passed: {passed}")
    print(f"Failed: {total - passed}")
    
    if passed == total:
        print("\n🎉 All tests passed! You're ready to use FinCrime Guardian with AI Hub!")
        print("\nNext steps:")
        print("  1. Setup models: python scripts/setup_models_aihub.py")
        print("  2. Run demo: python app/main.py --demo-mode")
        print("  3. Run with models: python app/main.py --models-dir models")
    else:
        print("\n⚠ Some tests failed. Please fix the issues above.")
        print("\nQuick fixes:")
        print("  - Install qai-hub: pip install qai-hub")
        print("  - Configure AI Hub: qai-hub configure --api_token YOUR_TOKEN")
        print("  - Install dependencies: pip install -r requirements.txt")


def main():
    """Run all tests."""
    print("="*60)
    print("FinCrime Guardian - AI Hub Setup Test")
    print("="*60)
    print("\nThis script verifies your AI Hub setup and dependencies.")
    print("Running tests...\n")
    
    results = []
    
    # Run tests
    results.append(test_aihub_installation())
    
    if results[0]:  # Only continue if qai-hub is installed
        config_ok, devices = test_aihub_configuration()
        results.append(config_ok)
        
        if config_ok:  # Only test manager if configured
            results.append(test_aihub_manager())
        else:
            results.append(False)
    else:
        results.append(False)
        results.append(False)
    
    results.append(test_model_directories())
    results.append(test_dependencies())
    results.append(test_fincrime_guardian_imports())
    
    # Show summary
    show_summary(results)


if __name__ == "__main__":
    main()

