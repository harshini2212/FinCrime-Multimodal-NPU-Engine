# FinCrime Guardian - Architecture Documentation

## System Overview

FinCrime Guardian is an on-device financial fraud detection system that runs entirely on a Snapdragon NPU-enabled laptop. All processing happens locally—no data ever leaves the device.

## High-Level Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    FinCrime Guardian                            │
│              On-Device Fraud Detection System                   │
│                    (Snapdragon NPU)                             │
└─────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────┐
│                        Input Layer                               │
├─────────────────────────────────────────────────────────────────┤
│  Camera Stream  │  Microphone  │  Screenshots/Uploads           │
│  (USB/Webcam)   │  (Live Audio) │  (SMS/Email Text)             │
└────────┬────────┴───────┬───────┴───────────────┬───────────────┘
         │                 │                       │
         ▼                 ▼                       ▼
┌─────────────────────────────────────────────────────────────────┐
│                     Capture Layer                                │
├─────────────────────────────────────────────────────────────────┤
│  Video Capturer    │  Audio Streamer   │  Text Extractor        │
│  → Frames (30 FPS) │  → 1-5s Buffers   │  → OCR                 │
└────────┬───────────┴─────────┬─────────┴─────────┬──────────────┘
         │                     │                    │
         ▼                     ▼                    ▼
┌─────────────────────────────────────────────────────────────────┐
│                    Preprocessing Layer                           │
├─────────────────────────────────────────────────────────────────┤
│  Frame Resize/Normalize  │  Audio Framing  │  Text Cleanup      │
│  → Model Input Format    │  → Features     │  → Normalized      │
└────────┬─────────────────┴────────┬────────┴────────┬───────────┘
         │                          │                 │
         ▼                          ▼                 ▼
┌─────────────────────────────────────────────────────────────────┐
│              Model Inference Layer (NPU-Accelerated)             │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐         │
│  │   Vision     │  │    Audio     │  │     Text     │         │
│  │              │  │              │  │              │         │
│  │  YOLOv8-N    │  │  Whisper-    │  │  SLM         │         │
│  │  (INT8)      │  │  tiny (INT8) │  │  (INT8)      │         │
│  │              │  │              │  │              │         │
│  │  • Object    │  │  • Transcribe│  │  • Classify  │         │
│  │  • Tamper    │  │  • Keywords  │  │  • Explain   │         │
│  │  • QR Codes  │  │  • Urgency   │  │  • URLs      │         │
│  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘         │
│         │                 │                  │                  │
│         └─────────────────┴──────────────────┘                  │
│                          │                                      │
│                    ┌─────▼──────┐                              │
│                    │     OCR    │                              │
│                    │  Model/    │                              │
│                    │ Tesseract  │                              │
│                    └─────┬──────┘                              │
└──────────────────────────┼──────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────────┐
│                    Risk Fusion Engine                            │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  Per-Modality Scores → Normalized [0, 1]                        │
│                                                                  │
│  z = Σ(w_i * s_i) + b  (Weighted Linear Combination)           │
│                                                                  │
│  R = σ(α * (z - τ))    (Sigmoid Activation)                    │
│                                                                  │
│  ┌─────────────────────────────────────────┐                   │
│  │  Modality        │  Weight  │  Score    │                   │
│  ├─────────────────────────────────────────┤                   │
│  │  Vision          │  0.25    │  s_v      │                   │
│  │  OCR/URL         │  0.25    │  s_o      │                   │
│  │  Audio           │  0.20    │  s_a      │                   │
│  │  Text            │  0.25    │  s_t      │                   │
│  │  Transaction     │  0.05    │  s_x      │                   │
│  └─────────────────────────────────────────┘                   │
│                                                                  │
│  → Unified Risk Score [0, 1]                                    │
│  → Top-K Modality Contributions                                 │
│  → Explainable Evidence                                         │
└──────────────────────────┬───────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────────┐
│                    Output & Persistence Layer                    │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  ┌──────────────────┐  ┌──────────────────┐                   │
│  │  Risk Alert      │  │  Encrypted Logs  │                   │
│  │  (Explanation)   │  │  (SQLite + Fernet)│                  │
│  └──────────────────┘  └──────────────────┘                   │
│                                                                  │
│  ┌──────────────────────────────────────────────┐              │
│  │  Visual Overlay (UI)                         │              │
│  │  • Bounding Boxes                            │              │
│  │  • Risk Badges                               │              │
│  │  • Real-time Scores                          │              │
│  └──────────────────────────────────────────────┘              │
└─────────────────────────────────────────────────────────────────┘
```

## Component Details

### 1. Capture Layer

#### Video Capturer (`app/camera.py`)
- **Technology**: OpenCV VideoCapture
- **Frame Rate**: 30 FPS (configurable)
- **Resolution**: 1280x720 (configurable)
- **Features**: Threaded capture loop, frame callback support

#### Audio Streamer (`app/audio.py`)
- **Technology**: PyAudio
- **Sample Rate**: 16kHz (Whisper-compatible)
- **Buffer**: Rolling buffer (1-5 seconds)
- **Features**: Continuous streaming, chunk callbacks

#### Text Extractor (`src/utils/ocr.py`)
- **Technology**: ONNX OCR model or Tesseract fallback
- **Features**: Text extraction, URL/email detection, text cleanup

### 2. Preprocessing Layer

#### Vision Preprocessing
- **Resize**: Maintain aspect ratio, pad to 640x640
- **Normalization**: BGR→RGB, normalize to [0, 1]
- **Format**: CHW format with batch dimension

#### Audio Preprocessing
- **Mono Conversion**: Stereo → mono averaging
- **Normalization**: Normalize to [-1, 1]
- **Resampling**: Ensure 16kHz (if needed)

#### OCR Preprocessing
- **Grayscale Conversion**: BGR → grayscale
- **Denoising**: Fast non-local means denoising
- **Contrast Enhancement**: CLAHE (Contrast Limited Adaptive Histogram Equalization)
- **Binarization**: Adaptive thresholding

### 3. Model Inference Layer

#### Vision Engine (`src/inference/vision.py`)

**Model**: YOLOv8-N (Quantized INT8)

**Input**:
- Format: RGB image, 640x640, normalized [0, 1], CHW format
- Shape: [1, 3, 640, 640]

**Output**:
- Detections: List of bounding boxes with confidence and class
- Classes: suspicious_invoice, tampered_atm, tampered_pos, fake_id, counterfeit_bill, etc.

**Postprocessing**:
- Non-Maximum Suppression (NMS)
- Confidence thresholding
- Coordinate transformation (model → pixel space)

**Features**:
- Object detection (invoices, ATM tampering)
- Document tamper detection (edge analysis, lighting inconsistencies)
- QR code detection (OpenCV QRCodeDetector)

#### Audio Engine (`src/inference/audio.py`)

**Model**: Whisper-tiny (Quantized INT8)

**Input**:
- Format: 16kHz mono audio, float32, [-1, 1]
- Length: Variable (typically 3-5 seconds)

**Output**:
- Transcript: Text transcription
- Keywords: Detected scam keywords
- Urgency Score: Urgency detection score

**Features**:
- Real-time transcription
- Scam keyword spotting (high-risk/medium-risk keywords)
- Urgency detection (temporal markers)

#### Text Engine (`src/inference/text.py`)

**Model**: Small LLM (Gemma-2B or Phi-3-mini, Quantized INT8)

**Input**:
- Format: Tokenized text (max 512 tokens)
- Source: OCR text, audio transcript, or user-uploaded text

**Output**:
- Classification: "fraud" or "legitimate"
- Confidence: Classification confidence [0, 1]
- URLs: Extracted URLs with risk analysis
- Explanation: Human-readable risk explanation

**Features**:
- Text classification (fraud/legitimate)
- URL extraction and risk scoring
- Email/phone number extraction
- Explanation generation

### 4. Risk Fusion Engine (`src/fusion/fuse.py`)

#### Algorithm

**Weighted Linear Combination**:
```
z = Σ(w_i * s_i) + b
```

Where:
- `s_i` = modality score [0, 1]
- `w_i` = modality weight (normalized to sum to 1.0)
- `b` = bias term (-0.1)

**Default Weights**:
- Vision (s_v): 0.25
- OCR/URL (s_o): 0.25
- Audio (s_a): 0.20
- Text (s_t): 0.25
- Transaction (s_x): 0.05 (optional)

**Sigmoid Activation**:
```
R = σ(α * (z - τ))
```

Where:
- `σ(x) = 1 / (1 + exp(-x))` (sigmoid function)
- `α` = sharpness parameter (8.0)
- `τ` = threshold (0.5)

**Threshold**:
- Alert threshold: R > 0.7 (HIGH_RISK)
- Medium risk: 0.4 < R ≤ 0.7 (MEDIUM_RISK)
- Low risk: R ≤ 0.4 (LOW_RISK)

#### Temporal Aggregation

- **Sliding Window**: Last 10 scores per modality
- **Temporal Averaging**: Weight recent scores more heavily

#### Explainable Evidence

- **Top-K Contributors**: Returns top 3 contributing modalities
- **Raw Evidence**: Bounding boxes, transcript snippets, OCR lines, URLs
- **Explanation**: Human-readable explanation generated by SLM

#### Calibration

- **Grid Search**: Optimize weights on validation set
- **SGD**: Gradient descent optimization (optional)
- **Loss Function**: Cross-entropy between predicted and true labels

### 5. Persistence Layer (`src/utils/logger.py`)

#### Encrypted Logging

**Technology**:
- **Database**: SQLite
- **Encryption**: Fernet (symmetric encryption from `cryptography`)

**Schema**:
```sql
CREATE TABLE risk_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    risk_score REAL NOT NULL,
    classification TEXT,
    evidence_encrypted BLOB,
    explanation TEXT,
    modality_scores TEXT,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);
```

**Privacy Features**:
- Evidence encrypted before storage
- User-only access (no cloud sync by default)
- Optional export (user-initiated)

### 6. NPU Deployment

#### Quantization Pipeline

1. **Export from PyTorch → ONNX**:
   ```bash
   python export_to_onnx.py --model yolov8n --output yolov8n.onnx
   ```

2. **Quantize to INT8**:
   ```bash
   python -m onnxruntime.quantization.quantize \
     --input yolov8n.onnx \
     --output yolov8n_int8.onnx \
     --mode IntegerOps
   ```

3. **Load with QNN Provider**:
   ```python
   import onnxruntime as ort
   sess = ort.InferenceSession(
       'yolov8n_int8.onnx',
       providers=['QNNExecutionProvider', 'CPUExecutionProvider']
   )
   ```

#### AI Hub Workflow (Recommended)

1. Upload model to [Qualcomm AI Hub](https://app.aihub.qualcomm.com)
2. Use "Export for Device" workflow
3. Download optimized ONNX package (INT8 quantized, NPU-optimized)
4. Place in `models/` directory

#### Performance Optimization

- **Graph Optimization**: ONNX Runtime graph optimization enabled
- **Provider Priority**: QNN provider preferred, CPU fallback
- **Batch Processing**: Single-batch inference (real-time constraints)
- **Memory Management**: Model loading optimized for memory efficiency

## Data Flow

### Real-Time Video + Audio Pipeline

```
1. Camera → Frame (30 FPS)
   ↓
2. Vision Preprocessing → YOLOv8-N → Detections + Tamper Score
   ↓
3. OCR Processing → Text + URLs
   ↓
4. Text Classification (SLM) → Text Score
   ↓
5. Risk Fusion → Unified Score

1. Microphone → Audio Chunk (3-5s)
   ↓
2. Audio Preprocessing → Whisper-tiny → Transcript
   ↓
3. Keyword Detection → Audio Score
   ↓
4. Text Classification (SLM) → Text Score
   ↓
5. Risk Fusion → Unified Score

6. If Unified Score > Threshold → Alert + Log
```

### Image Upload Pipeline

```
1. User Uploads Image (Screenshot/SMS/Email)
   ↓
2. OCR Processing → Text + URLs
   ↓
3. Vision Processing → Detections + Tamper Score
   ↓
4. Text Classification (SLM) → Text Score
   ↓
5. Risk Fusion → Unified Score + Explanation
   ↓
6. Display Result to User
```

## Security & Privacy

### On-Device Processing

- **No Cloud Dependencies**: All processing runs locally
- **No Data Transmission**: Data never leaves the device
- **Encrypted Storage**: Logs encrypted before storage
- **User-Only Access**: Logs accessible only by device user

### Encryption

- **Algorithm**: Fernet (symmetric encryption)
- **Key Management**: Device-specific key generation (in production, use secure key management)
- **Evidence Encryption**: All evidence encrypted before database storage

## Performance Characteristics

### Latency Targets

- **Vision Inference**: < 20ms (NPU)
- **Audio Inference**: < 100ms (NPU)
- **Text Inference**: < 150ms (NPU)
- **End-to-End (Frame)**: < 200ms (NPU)
- **End-to-End (Audio)**: < 250ms (NPU)

### Memory Footprint

- **Model Memory**: ~500MB (INT8 quantization)
- **Working Memory**: ~100MB (buffers, preprocessing)
- **Total**: ~600MB

### Energy Efficiency

- **NPU Utilization**: ~70% average
- **Energy Savings**: ~75% vs CPU-only
- **Battery Impact**: Minimal (NPU optimized for efficiency)

## Extensibility

### Adding New Modalities

1. Create inference module in `src/inference/`
2. Implement `infer()` method returning score [0, 1] + evidence
3. Register in fusion engine weights
4. Update main application pipeline

### Adding New Models

1. Export model to ONNX
2. Quantize to INT8
3. Place in `models/` directory
4. Update model paths in `app/main.py`

### Custom Calibration

1. Prepare validation dataset (modality scores + labels)
2. Run `RiskFusionEngine.calibrate()` with validation data
3. Save optimized weights
4. Load weights in application initialization

## Deployment Considerations

### System Requirements

- **OS**: Windows 11 (ARM64)
- **Hardware**: Snapdragon X Elite or similar (NPU-enabled)
- **Python**: 3.9+
- **Qualcomm QNN SDK**: Installed and configured

### Model Deployment

- **Quantization**: INT8 for optimal NPU performance
- **Accuracy Trade-off**: Acceptable degradation < 2-3%
- **Validation**: Test on held-out validation set

### Production Readiness

- **Error Handling**: Robust error handling and fallbacks
- **Logging**: Comprehensive logging for debugging
- **Testing**: Unit tests and integration tests
- **Documentation**: API documentation and usage guides

---

For implementation details, see source code in `src/` and `app/` directories.

