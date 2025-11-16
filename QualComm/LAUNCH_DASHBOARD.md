# 🚀 Launch Dashboard - Instructions

## Quick Launch

Run this command in your terminal:

```bash
streamlit run app/ui/dashboard.py
```

**OR** use the launch script:

```bash
python run_dashboard.py
```

## What Happens

1. Streamlit server starts on port 8501
2. Your browser automatically opens to `http://localhost:8501`
3. You'll see the FinCrime Guardian dashboard with 6 pages

## If Browser Doesn't Open Automatically

1. Look for the URL in the terminal output (usually `http://localhost:8501`)
2. Copy and paste it into your browser
3. Or manually go to: `http://localhost:8501`

## Dashboard Pages

You'll see 6 pages in the sidebar:

1. **📊 Dashboard** - Overview with metrics
2. **🎥 Real-Time Detection** - Live camera feed
3. **⚡ Model Performance** - NPU benchmarks
4. **🔀 Risk Fusion** - Interactive algorithm
5. **🧪 Interactive Demo** - Test with uploads
6. **🏗️ Architecture** - System overview

## To Stop

Press `Ctrl+C` in the terminal where Streamlit is running.

## Troubleshooting

If you get an error about Streamlit not found:
```bash
pip install streamlit plotly pandas pillow
```

If port 8501 is already in use:
```bash
streamlit run app/ui/dashboard.py --server.port 8502
```

---

**Enjoy the interactive dashboard!** 🛡️



