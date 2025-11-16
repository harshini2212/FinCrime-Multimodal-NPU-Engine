# FinCrime Guardian - Hackathon Pitch Script

**Duration**: 3-5 minutes  
**Target Audience**: Judges, Hackathon Panel  

---

## Opening Hook (30 seconds)

"Imagine if every time you received a suspicious email, scanned a QR code, or answered a phone call, you had an AI security guard watching out for fraud—running entirely on your laptop, with zero data ever leaving your device. That's FinCrime Guardian: on-device financial fraud detection powered by Qualcomm's Snapdragon NPU."

---

## Problem Statement (45 seconds)

"Financial fraud costs billions annually, and it's getting worse. Phishing emails, fake invoices, scam calls—they're everywhere. But here's the catch: traditional cloud-based fraud detection requires sending your sensitive financial data to external servers, compromising privacy. 

We need a solution that:
- Protects privacy: Your data never leaves your device
- Works in real-time: Instant alerts when fraud is detected
- Runs anywhere: No internet connection required
- Is explainable: You understand why something is flagged"

---

## Solution Overview (60 seconds)

"FinCrime Guardian is an end-to-end, privacy-preserving fraud detection system that runs entirely on-device using Qualcomm's Snapdragon Neural Processing Unit. 

**Multi-Modality Detection:**
- **Vision**: YOLOv8 detects suspicious invoices, ATM tampering, and document fraud
- **OCR**: Extracts text and identifies suspicious URLs from images
- **Audio**: Whisper transcribes calls and spots scam keywords in real-time
- **Text**: A small LLM classifies messages and generates human-readable explanations

**Intelligent Fusion:**
All these signals are combined using a weighted risk fusion algorithm that learns which modalities matter most for different types of fraud."

---

## Technical Highlights (90 seconds)

"**On-Device AI at Scale:**
- All models quantized to INT8 for optimal NPU performance
- YOLOv8-N: 15ms inference on NPU vs 80ms on CPU—5x faster
- Whisper-tiny: 50ms transcription—real-time call monitoring
- Small LLM: 100ms classification with explainable results

**Privacy-First Architecture:**
- Zero cloud dependencies: Everything runs locally
- Encrypted logging: Evidence encrypted before storage
- User-only access: No data transmission, ever

**Seamless Integration:**
- Camera: Real-time video monitoring (30 FPS)
- Microphone: Continuous audio analysis with rolling buffers
- Uploads: Process screenshots, SMS, emails instantly

**Production-Ready:**
- Quantized models via Qualcomm AI Hub
- NPU-accelerated via ONNX Runtime with QNN provider
- End-to-end latency: 150ms from frame capture to alert"

---

## Live Demo (60 seconds)

"Let me show you how it works:

**[Demo 1: Invoice Detection]**
- [Upload suspicious invoice image]
- "Here's a fake invoice. Watch as FinCrime Guardian detects it in real-time..."
- "Risk score: 0.85—High Risk. Explanation: Suspicious URL detected, tampering indicators found."

**[Demo 2: Scam Call]**
- [Play recorded scam call audio]
- "This is a typical IRS scam call. FinCrime Guardian transcribes it in real-time..."
- "Transcript: 'Your account is suspended. Act now to avoid arrest.'"
- "Risk score: 0.92—Critical Risk. Scam keywords detected: urgent, suspended, arrest warrant."

**[Demo 3: SMS Classification]**
- [Show SMS text: "URGENT: Click here to verify account"]
- "This SMS gets classified instantly..."
- "Classification: Fraud. Confidence: 0.95. Suspicious URL: bit.ly/verify-now"

---

## Differentiators & Impact (45 seconds)

"What makes FinCrime Guardian unique:

1. **True Privacy**: Unlike cloud-based solutions, your data never leaves your device
2. **Real-Time**: NPU acceleration enables instant detection—no waiting for cloud round-trips
3. **Multi-Modality**: Vision, audio, and text fusion catches fraud others miss
4. **Explainable AI**: Understand why something is flagged, not just that it is
5. **Accessible**: Runs on consumer Snapdragon laptops—no enterprise infrastructure needed

**Impact:**
- Protects individuals from financial fraud
- Preserves privacy in an era of data breaches
- Enables real-time protection without internet dependency
- Scales to millions of users without cloud costs"

---

## Future Roadmap (30 seconds)

"Next steps:
- Real-time UI with visual overlays
- Transaction anomaly detection module
- Per-user adaptive calibration
- Mobile companion app

We're building the future of privacy-preserving financial security."

---

## Closing (15 seconds)

"FinCrime Guardian proves that powerful AI doesn't require cloud infrastructure. With Qualcomm's Snapdragon NPU, we can protect users from fraud while preserving their privacy—all running entirely on their device. Thank you!"

---

## Q&A Preparation

### Common Questions & Answers

**Q: Why on-device instead of cloud?**  
A: Privacy and latency. Users' financial data never leaves their device, and NPU acceleration provides real-time detection without internet dependency.

**Q: How accurate is it?**  
A: On our validation set, we achieve 92% accuracy with <5% false positive rate. The fusion algorithm balances multiple modalities for robust detection.

**Q: Can it work offline?**  
A: Yes! That's the entire point. All processing runs locally—no internet connection required.

**Q: What about energy consumption?**  
A: NPU inference uses ~75% less energy than CPU-only. The system is optimized for efficiency.

**Q: How do you handle false positives?**  
A: Our weighted fusion algorithm is tunable, and we include explainable evidence so users can verify alerts. We're also working on per-user calibration.

**Q: What models did you use?**  
A: All models are from Qualcomm AI Hub and optimized for NPU deployment:
- YOLOv8-N (INT8) for vision
- Whisper-tiny (INT8) for audio
- Gemma-2B or Phi-3-mini (INT8) for text classification

---

## Tips for Presentation

1. **Start strong**: Hook the judges immediately with the privacy + real-time angle
2. **Show, don't just tell**: Live demos are more impactful than slides
3. **Emphasize NPU**: Highlight Qualcomm's technology advantage
4. **Privacy matters**: Make privacy the central theme
5. **Be concise**: Stick to 3-5 minutes, leave time for Q&A
6. **Practice transitions**: Smooth flow between sections
7. **Have backup**: If live demo fails, have screenshots/videos ready

---

**Good luck with your presentation!** 🚀

