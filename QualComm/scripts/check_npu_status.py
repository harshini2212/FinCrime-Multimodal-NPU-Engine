#!/usr/bin/env python3
"""
Check NPU Status and Configuration
Verifies if Qualcomm NPU (QNN) is available and configured correctly.
"""

import sys
from pathlib import Path

def check_onnxruntime_providers():
    """Check available ONNX Runtime providers."""
    print("=" * 60)
    print("ONNX Runtime Provider Check")
    print("=" * 60)
    
    try:
        import onnxruntime as ort
        version = ort.__version__
        providers = ort.get_available_providers()
        
        print(f"[OK] ONNX Runtime version: {version}")
        print(f"[OK] Available providers: {providers}")
        
        has_qnn = 'QNNExecutionProvider' in providers
        has_qnn_alt = any('QNN' in p.upper() for p in providers)
        
        if has_qnn or has_qnn_alt:
            qnn_providers = [p for p in providers if 'QNN' in p.upper()]
            print(f"\n[NPU] NPU SUPPORT DETECTED!")
            print(f"      QNN Providers: {qnn_providers}")
            return True
        else:
            print(f"\n[WARN] NPU NOT AVAILABLE")
            print(f"       QNNExecutionProvider not found in available providers")
            print(f"       Current providers: {providers}")
            return False
            
    except ImportError:
        print("[ERROR] ONNX Runtime not installed")
        return False
    except Exception as e:
        print(f"[ERROR] Error checking providers: {e}")
        return False


def check_qnn_sdk():
    """Check if QNN SDK is installed."""
    print("\n" + "=" * 60)
    print("QNN SDK Check")
    print("=" * 60)
    
    import os
    
    # Common QNN SDK paths
    qnn_paths = [
        os.environ.get('QNN_SDK_ROOT'),
        os.environ.get('QNN_SDK_PATH'),
        r'C:\Qualcomm\QNN',
        r'C:\Program Files\Qualcomm\QNN',
    ]
    
    found = False
    for path in qnn_paths:
        if path and Path(path).exists():
            print(f"[OK] QNN SDK found at: {path}")
            found = True
            break
    
    if not found:
        print("[WARN] QNN SDK not found in common locations")
        print("       Checked environment variables: QNN_SDK_ROOT, QNN_SDK_PATH")
        print("       Checked paths: C:\\Qualcomm\\QNN, C:\\Program Files\\Qualcomm\\QNN")
    
    return found


def check_aihub():
    """Check Qualcomm AI Hub configuration."""
    print("\n" + "=" * 60)
    print("Qualcomm AI Hub Check")
    print("=" * 60)
    
    try:
        from qai_hub import hub
        print("[OK] qai-hub package installed")
        
        # Try to check configuration
        try:
            # This will fail if not configured, which is fine
            devices = hub.Device.list()
            print(f"[OK] AI Hub configured - {len(devices)} device(s) available")
            return True
        except Exception as e:
            print(f"[WARN] AI Hub not configured: {e}")
            print("       Run: qai-hub configure --api_token YOUR_TOKEN")
            return False
    except ImportError:
        print("[WARN] qai-hub not installed")
        print("       Install with: pip install qai-hub")
        return False


def main():
    """Main check function."""
    print("\n" + "=" * 60)
    print("FinCrime Guardian - NPU Status Check")
    print("=" * 60)
    print()
    
    onnx_ok = check_onnxruntime_providers()
    qnn_sdk_ok = check_qnn_sdk()
    aihub_ok = check_aihub()
    
    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)
    
    if onnx_ok:
        print("[SUCCESS] NPU is READY - QNN provider is available!")
        print("         Your models will run on NPU automatically.")
    else:
        print("[INFO] NPU is NOT available - running on CPU")
        print("\nTo enable NPU:")
        print("1. Install Qualcomm QNN SDK")
        print("   Download from: https://developer.qualcomm.com/docs/qnn/")
        print("2. Install ONNX Runtime with QNN provider support")
        print("   Follow Qualcomm's installation guide for your platform")
        print("3. Set QNN_SDK_ROOT environment variable")
        print("4. Restart your application")
    
    if qnn_sdk_ok and not onnx_ok:
        print("\n[TIP] QNN SDK is installed but ONNX Runtime doesn't see it.")
        print("      You may need to rebuild ONNX Runtime with QNN support,")
        print("      or install a pre-built version with QNN provider.")
    
    print("\n" + "=" * 60)
    print()


if __name__ == "__main__":
    main()

