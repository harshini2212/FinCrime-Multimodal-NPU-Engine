"""
Show FinCrime Guardian Project Structure

Visual representation of the project layout.
"""

from pathlib import Path
import os

def show_structure(directory, prefix="", max_depth=3, current_depth=0):
    """Recursively show directory structure."""
    if current_depth > max_depth:
        return
    
    items = sorted(directory.iterdir())
    dirs = [item for item in items if item.is_dir() and not item.name.startswith('.')]
    files = [item for item in items if item.is_file() and not item.name.startswith('__pycache__')]
    
    # Filter out common ignored items
    dirs = [d for d in dirs if d.name not in ['__pycache__', '.git', '.idea']]
    files = [f for f in files if not f.suffix in ['.pyc', '.pyo']]
    
    # Show directories
    for i, d in enumerate(dirs):
        is_last_dir = (i == len(dirs) - 1) and len(files) == 0
        current_prefix = "└── " if is_last_dir else "├── "
        print(f"{prefix}{current_prefix}{d.name}/")
        
        next_prefix = prefix + ("    " if is_last_dir else "│   ")
        show_structure(d, next_prefix, max_depth, current_depth + 1)
    
    # Show files
    for i, f in enumerate(files):
        is_last = i == len(files) - 1
        current_prefix = "└── " if is_last else "├── "
        try:
            size = f.stat().st_size if f.exists() else 0
            size_str = f" ({size:,} bytes)" if size > 0 else ""
        except:
            size_str = ""
        print(f"{prefix}{current_prefix}{f.name}{size_str}")

if __name__ == "__main__":
    print("="*70)
    print("FinCrime Guardian - Project Structure")
    print("="*70)
    
    project_root = Path(__file__).parent.parent
    print(f"\nProject Root: {project_root}")
    print("\nfincrime-guardian/")
    
    show_structure(project_root, "", max_depth=3)
    
    print("\n" + "="*70)
    print("Key Components:")
    print("="*70)
    print("""
📁 app/                    Application entry point
  ├── main.py             Main orchestration & event loop
  ├── camera.py           Video capture module
  └── audio.py            Audio capture module

📁 src/                    Core modules
  ├── inference/          Model inference engines
  │   ├── vision.py       YOLOv8 inference (NPU-accelerated)
  │   ├── audio.py        Whisper inference (NPU-accelerated)
  │   └── text.py         SLM inference (NPU-accelerated)
  ├── fusion/             Risk fusion engine
  │   └── fuse.py         Fusion algorithm (weighted + sigmoid)
  └── utils/              Utilities
      ├── aihub.py        AI Hub integration ✨ NEW
      ├── ocr.py          OCR processing
      └── logger.py       Encrypted logging

📁 scripts/                Automation scripts ✨ NEW
  ├── setup_models_aihub.py   Automated model setup via AI Hub
  └── test_aihub_demo.py      AI Hub integration demo

📁 models/                 Optimized ONNX models (created by setup script)

📁 docs/                   Documentation
  ├── ARCHITECTURE.md     Detailed architecture docs
  ├── AIHUB_INTEGRATION.md    AI Hub integration guide ✨ NEW
  ├── AIHUB_QUICK_START.md    5-minute AI Hub guide ✨ NEW
  ├── PITCH_SCRIPT.md     Hackathon pitch script
  └── QUICK_START.md      Quick start guide

📁 demos/                  Demo scripts
  ├── demo_benchmark.py   Performance benchmarking
  └── demo_script.py      Hackathon demo script

📄 README.md              Comprehensive documentation
📄 requirements.txt       Python dependencies (includes qai-hub)
📄 LICENSE                MIT License
""")
    
    print("="*70)

