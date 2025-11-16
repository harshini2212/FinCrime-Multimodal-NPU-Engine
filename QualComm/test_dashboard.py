"""
Quick test script for dashboard - checks if everything is ready
"""

import sys
from pathlib import Path

print("="*70)
print("FinCrime Guardian - Dashboard Test")
print("="*70)

# Check dependencies
print("\n[1] Checking dependencies...")
deps = {
    'streamlit': 'Streamlit',
    'plotly': 'Plotly',
    'pandas': 'Pandas',
    'PIL': 'Pillow'
}

missing = []
for module, name in deps.items():
    try:
        __import__(module)
        print(f"✓ {name} installed")
    except ImportError:
        print(f"✗ {name} missing")
        missing.append(name)

if missing:
    print(f"\n⚠ Missing dependencies: {', '.join(missing)}")
    print("Install with: pip install streamlit plotly pandas pillow")
    sys.exit(1)

# Check dashboard file
print("\n[2] Checking dashboard file...")
dashboard_path = Path(__file__).parent / "app" / "ui" / "dashboard.py"
if dashboard_path.exists():
    print(f"✓ Dashboard file found: {dashboard_path}")
else:
    print(f"✗ Dashboard file not found: {dashboard_path}")
    sys.exit(1)

# Check other dependencies
print("\n[3] Checking core dependencies...")
try:
    import numpy
    import cv2
    print("✓ NumPy installed")
    print("✓ OpenCV installed")
except ImportError as e:
    print(f"⚠ Some dependencies missing: {e}")

print("\n" + "="*70)
print("Dashboard is ready to launch!")
print("="*70)
print("""
To launch the dashboard, run:

    python -m streamlit run app/ui/dashboard.py

OR

    python run_dashboard.py

The dashboard will open automatically in your browser at:
    http://localhost:8501

Press Ctrl+C to stop the dashboard.
""")
print("="*70)

