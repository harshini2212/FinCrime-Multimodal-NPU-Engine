# FinCrime Guardian - Interactive Dashboard Guide

## Overview

The FinCrime Guardian Interactive Dashboard is a Streamlit-based web application designed to showcase all features of the system to judges and demonstrate the complexity and capabilities of the fraud detection system.

## Features

The dashboard includes **6 interactive pages**:

1. **📊 Dashboard** - Main overview with real-time metrics and risk history
2. **🎥 Real-Time Detection** - Live camera feed with detection overlays
3. **⚡ Model Performance** - NPU vs CPU benchmarks and performance metrics
4. **🔀 Risk Fusion** - Interactive visualization of the fusion algorithm
5. **🧪 Interactive Demo** - Test with uploaded images, text, or audio
6. **🏗️ Architecture** - System architecture and technology stack

## Quick Start

### Launch the Dashboard

```bash
# Option 1: Use the launch script
python run_dashboard.py

# Option 2: Direct Streamlit command
streamlit run app/ui/dashboard.py
```

The dashboard will automatically open in your browser at `http://localhost:8501`

### Stop the Dashboard

Press `Ctrl+C` in the terminal to stop the server.

## Page Details

### 📊 Dashboard Page

**Features:**
- Real-time metrics (Total Detections, Frames Processed, Avg Risk Score, High Risk Alerts)
- Live risk score history chart
- Recent risk alerts with explanations
- Color-coded risk levels (High/Medium/Low)

**Use Case:** Overview of system status and recent activity.

### 🎥 Real-Time Detection Page

**Features:**
- Live camera feed with bounding boxes
- Real-time risk score overlay
- Detection results panel
- Modality contribution visualization
- Processing time metrics

**Use Case:** Demonstrate real-time fraud detection in action.

**Requirements:**
- Webcam/camera connected
- Camera permissions enabled

### ⚡ Model Performance Page

**Features:**
- NPU vs CPU latency comparison charts
- End-to-end pipeline performance
- Detailed performance metrics table
- Model architecture information
- Energy savings statistics

**Use Case:** Showcase NPU acceleration benefits and performance.

### 🔀 Risk Fusion Page

**Features:**
- Interactive weight adjustment sliders
- Real-time fusion calculation
- Modality contribution visualization
- Formula explanation
- Example calculations

**Use Case:** Demonstrate the complexity and explainability of the fusion algorithm.

### 🧪 Interactive Demo Page

**Features:**
- **Image Upload Tab**: Upload and analyze images (invoices, screenshots)
- **Text Input Tab**: Analyze text/SMS for fraud indicators
- **Audio Upload Tab**: Upload audio files for analysis

**Use Case:** Let judges test the system with their own inputs.

### 🏗️ Architecture Page

**Features:**
- System architecture diagram
- Key features overview
- Technology stack details
- Data flow visualization

**Use Case:** Explain the technical complexity and design decisions.

## Customization

### Adding Custom Data

To add custom demo data or modify visualizations, edit `app/ui/dashboard.py`:

- **Dashboard metrics**: Modify `main_dashboard()` function
- **Performance data**: Update benchmark data in `model_performance()`
- **Fusion examples**: Adjust example scores in `risk_fusion_viz()`

### Styling

The dashboard uses custom CSS for styling. Modify the CSS in the `st.markdown()` call at the top of `dashboard.py`.

### Adding New Pages

1. Create a new function (e.g., `my_new_page()`)
2. Add it to the sidebar radio button in `main()`
3. Add routing in the `if page == ...` section

## Tips for Judges Presentation

1. **Start with Dashboard**: Show overview and recent activity
2. **Real-Time Demo**: Use Real-Time Detection page for live demonstration
3. **Show Complexity**: Use Risk Fusion page to explain the algorithm
4. **Interactive Testing**: Let judges try Interactive Demo page
5. **Performance**: Show Model Performance page to highlight NPU benefits
6. **Architecture**: Use Architecture page to explain technical depth

## Troubleshooting

### Dashboard won't start

```bash
# Check if Streamlit is installed
pip install streamlit plotly pandas pillow

# Try running directly
streamlit run app/ui/dashboard.py
```

### Camera not working

- Check camera permissions in Windows Settings
- Try different camera IDs (0, 1, 2) in Real-Time Detection page
- Use demo mode if camera unavailable

### Import errors

```bash
# Install all dependencies
pip install -r requirements.txt
```

### Port already in use

```bash
# Use different port
streamlit run app/ui/dashboard.py --server.port 8502
```

## Screenshots

*Add screenshots of each page here for documentation*

## Next Steps

- Add more interactive visualizations
- Integrate with actual model inference (when models are available)
- Add export functionality for results
- Add comparison mode (before/after optimization)

---

**Enjoy showcasing FinCrime Guardian!** 🛡️

