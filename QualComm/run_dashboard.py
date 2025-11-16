"""
Launch script for FinCrime Guardian Dashboard

Run this to start the interactive Streamlit dashboard.
"""

import subprocess
import sys
from pathlib import Path

if __name__ == "__main__":
    dashboard_path = Path(__file__).parent / "app" / "ui" / "dashboard.py"
    
    print("="*70)
    print("FinCrime Guardian - Interactive Dashboard")
    print("="*70)
    print(f"\nStarting dashboard: {dashboard_path}")
    print("\nThe dashboard will open in your browser automatically.")
    print("Press Ctrl+C to stop.\n")
    
    try:
        subprocess.run([
            sys.executable, "-m", "streamlit", "run", str(dashboard_path),
            "--server.port", "8501",
            "--server.headless", "false"
        ])
    except KeyboardInterrupt:
        print("\n\nDashboard stopped.")
    except Exception as e:
        print(f"\nError: {e}")
        print("\nMake sure Streamlit is installed:")
        print("  pip install streamlit plotly pandas pillow")

