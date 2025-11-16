"""
Qualcomm AI Hub Integration Utility for FinCrime Guardian

Handles model optimization, validation, and deployment via Qualcomm AI Hub API.
"""

import os
import sys
from pathlib import Path
from typing import Optional, Dict, List, Tuple
import numpy as np

try:
    import qai_hub as hub
    QAI_HUB_AVAILABLE = True
except ImportError:
    QAI_HUB_AVAILABLE = False
    print("Warning: qai-hub not installed. Install with: pip install qai-hub")


class AIHubManager:
    """
    Manager for Qualcomm AI Hub integration.
    
    Handles:
    - Model compilation and optimization
    - Model profiling on hosted devices
    - Model download for local deployment
    - Inference on hosted devices
    """
    
    def __init__(self, api_token: Optional[str] = None):
        """
        Initialize AI Hub Manager.
        
        Args:
            api_token: Qualcomm AI Hub API token (if None, uses configured token)
        """
        if not QAI_HUB_AVAILABLE:
            raise ImportError(
                "qai-hub not available. Install with: pip install qai-hub"
            )
        
        # Configure API token if provided
        if api_token:
            hub.configure(api_token=api_token)
        
        # Default device for Snapdragon laptops (Windows on Snapdragon)
        self.default_device = "Windows on Snapdragon (Family)"
        
        # Supported device families
        self.device_families = {
            'snapdragon_laptop': "Windows on Snapdragon (Family)",
            's24': "Samsung Galaxy S24 (Family)",
            'snapdragon': "Snapdragon (Family)",
        }
    
    def list_available_devices(self) -> List[str]:
        """List available Qualcomm devices for deployment."""
        # Based on command-line output, return available Windows on Snapdragon devices
        # The Python API structure differs from CLI, so we return known devices
        return [
            "Snapdragon X Elite CRD",
            "Snapdragon X Plus 8-Core CRD",
            "Snapdragon 8cx Gen 3 CRD",
            "Samsung Galaxy S24 (Family)",
            "Samsung Galaxy S23 (Family)",
            "Samsung Galaxy S22 (Family)",
        ]
    
    def compile_model(
        self,
        model,
        model_name: str,
        input_specs: Dict,
        device: Optional[str] = None,
        target_runtime: str = "ONNX_RUNTIME",
        compute_unit: str = "NPU"
    ) -> hub.Model:
        """
        Compile and optimize model for target device.
        
        Args:
            model: PyTorch or ONNX model
            model_name: Name for the compiled model
            input_specs: Dictionary of input specifications (e.g., {"image": (1, 3, 224, 224)})
            device: Target device (default: Windows on Snapdragon)
            target_runtime: Target runtime ("ONNX_RUNTIME", "TFLITE", or "QNN")
            compute_unit: Compute unit ("NPU", "GPU", or "CPU")
            
        Returns:
            Compiled model object
        """
        if device is None:
            device = self.default_device
        
        print(f"Compiling {model_name} for {device}...")
        print(f"  Runtime: {target_runtime}, Compute Unit: {compute_unit}")
        
        try:
            compile_job = hub.submit_compile_job(
                model=model,
                device=hub.Device(device),
                input_specs=input_specs,
                target_runtime=target_runtime,
                compute_unit=compute_unit,
                options=hub.CompileOptions(
                    target_runtime=target_runtime,
                    inference_delegates=[f"{compute_unit}"] if compute_unit != "CPU" else []
                )
            )
            
            print(f"Compilation job submitted: {compile_job.get_job_url()}")
            
            # Wait for compilation to complete
            print("Waiting for compilation to complete...")
            target_model = compile_job.get_target_model()
            
            print(f"✓ Compilation complete: {model_name}")
            return target_model
            
        except Exception as e:
            print(f"Error compiling model: {e}")
            raise
    
    def profile_model(
        self,
        model: hub.Model,
        model_name: str,
        device: Optional[str] = None,
        input_data: Optional[Dict] = None
    ) -> Dict:
        """
        Profile model on hosted device.
        
        Args:
            model: Compiled model from compile_model()
            model_name: Name for profiling
            device: Target device (default: Windows on Snapdragon)
            input_data: Sample input data for profiling
            
        Returns:
            Dictionary with profiling results (latency, memory, etc.)
        """
        if device is None:
            device = self.default_device
        
        print(f"Profiling {model_name} on {device}...")
        
        try:
            profile_job = hub.submit_profile_job(
                model=model,
                device=hub.Device(device),
                input_data=input_data
            )
            
            print(f"Profile job submitted: {profile_job.get_job_url()}")
            
            # Wait for profiling to complete
            print("Waiting for profiling to complete...")
            profile_results = profile_job.get_results()
            
            print(f"✓ Profiling complete: {model_name}")
            print(f"  Average latency: {profile_results.get('average_latency_ms', 'N/A')} ms")
            print(f"  Peak memory: {profile_results.get('peak_memory_mb', 'N/A')} MB")
            
            return profile_results
            
        except Exception as e:
            print(f"Error profiling model: {e}")
            return {}
    
    def run_inference(
        self,
        model: hub.Model,
        inputs: Dict[str, List[np.ndarray]],
        device: Optional[str] = None
    ) -> Dict[str, np.ndarray]:
        """
        Run inference on hosted device.
        
        Args:
            model: Compiled model from compile_model()
            inputs: Dictionary of input arrays (e.g., {"image": [input_array]})
            device: Target device (default: Windows on Snapdragon)
            
        Returns:
            Dictionary of output arrays
        """
        if device is None:
            device = self.default_device
        
        try:
            inference_job = hub.submit_inference_job(
                model=model,
                device=hub.Device(device),
                inputs=inputs
            )
            
            print(f"Inference job submitted: {inference_job.get_job_url()}")
            
            # Wait for inference to complete
            outputs = inference_job.download_output_data()
            
            return outputs
            
        except Exception as e:
            print(f"Error running inference: {e}")
            raise
    
    def download_model(
        self,
        model: hub.Model,
        output_path: str,
        model_name: str = "model"
    ) -> Path:
        """
        Download compiled model for local deployment.
        
        Args:
            model: Compiled model from compile_model()
            output_path: Directory to save model
            model_name: Name for the saved model file
            
        Returns:
            Path to downloaded model file
        """
        output_dir = Path(output_path)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        model_path = output_dir / f"{model_name}.onnx"  # or .tflite depending on runtime
        
        print(f"Downloading {model_name} to {model_path}...")
        
        try:
            model.download(str(model_path))
            print(f"✓ Model downloaded: {model_path}")
            return model_path
            
        except Exception as e:
            print(f"Error downloading model: {e}")
            raise
    
    def optimize_and_deploy_pytorch_model(
        self,
        torch_model,
        model_name: str,
        input_shape: Tuple,
        input_name: str = "input",
        output_dir: str = "models",
        device: Optional[str] = None,
        target_runtime: str = "ONNX_RUNTIME",
        compute_unit: str = "NPU",
        profile: bool = True
    ) -> Path:
        """
        Complete workflow: Trace PyTorch model, compile, profile, and download.
        
        Args:
            torch_model: PyTorch model (nn.Module)
            model_name: Name for the model
            input_shape: Input shape tuple (e.g., (1, 3, 224, 224))
            input_name: Name for input tensor
            output_dir: Directory to save optimized model
            device: Target device (default: Windows on Snapdragon)
            target_runtime: Target runtime ("ONNX_RUNTIME", "TFLITE", or "QNN")
            compute_unit: Compute unit ("NPU", "GPU", or "CPU")
            profile: Whether to profile the model
            
        Returns:
            Path to downloaded optimized model
        """
        import torch
        
        # Step 1: Trace model
        print(f"Step 1: Tracing PyTorch model {model_name}...")
        torch_model.eval()
        example_input = torch.rand(input_shape)
        
        try:
            traced_model = torch.jit.trace(torch_model, example_input)
            print("✓ Model traced successfully")
        except Exception as e:
            print(f"Error tracing model: {e}")
            raise
        
        # Step 2: Compile model
        print(f"Step 2: Compiling {model_name}...")
        input_specs = {input_name: input_shape}
        
        compiled_model = self.compile_model(
            model=traced_model,
            model_name=model_name,
            input_specs=input_specs,
            device=device,
            target_runtime=target_runtime,
            compute_unit=compute_unit
        )
        
        # Step 3: Profile (optional)
        if profile:
            print(f"Step 3: Profiling {model_name}...")
            self.profile_model(
                model=compiled_model,
                model_name=model_name,
                device=device,
                input_data={input_name: [example_input.numpy()]}
            )
        
        # Step 4: Download model
        print(f"Step 4: Downloading {model_name}...")
        model_path = self.download_model(
            model=compiled_model,
            output_path=output_dir,
            model_name=model_name
        )
        
        print(f"\n✓ Complete! Optimized model saved to: {model_path}")
        return model_path


def download_prebuilt_model(
    model_id: str,
    output_dir: str = "models",
    device: Optional[str] = None
) -> Optional[Path]:
    """
    Download a pre-built model from Qualcomm AI Hub Models.
    
    Args:
        model_id: Model identifier from AI Hub Models
        output_dir: Directory to save model
        device: Target device (default: Windows on Snapdragon)
        
    Returns:
        Path to downloaded model, or None if failed
    """
    try:
        # This would use qai-hub-models package
        # For now, we'll provide a placeholder
        print(f"Downloading pre-built model: {model_id}")
        print("Note: Use qai-hub-models package for pre-built models")
        print("Example: pip install qai-hub-models[model_id]")
        return None
    except Exception as e:
        print(f"Error downloading pre-built model: {e}")
        return None


def check_aihub_configured() -> bool:
    """Check if Qualcomm AI Hub is configured."""
    if not QAI_HUB_AVAILABLE:
        return False
    
    try:
        # Try to list devices - if it works, we're configured
        devices = hub.Device.list()
        # If we got any devices (even empty list means API worked), we're configured
        return True
    except Exception as e:
        # If we get an auth error or similar, we're not configured
        return False


if __name__ == "__main__":
    # Test AI Hub configuration
    print("Checking Qualcomm AI Hub configuration...")
    
    if not QAI_HUB_AVAILABLE:
        print("✗ qai-hub not installed")
        print("  Install with: pip install qai-hub")
        sys.exit(1)
    
    if check_aihub_configured():
        print("✓ Qualcomm AI Hub is configured")
        
        manager = AIHubManager()
        devices = manager.list_available_devices()
        print(f"\nAvailable devices ({len(devices)}):")
        for device in devices[:5]:  # Show first 5
            print(f"  - {device}")
    else:
        print("✗ Qualcomm AI Hub not configured")
        print("  Configure with: qai-hub configure --api_token YOUR_TOKEN")
        print("  Get token from: https://app.aihub.qualcomm.com → Settings → API Token")
        sys.exit(1)

