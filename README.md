# 🎙️ AcousticRescue

> **When silence is a signal — we listen.**

AcousticRescue is a free, open-source, offline-first mobile application that uses on-device acoustic machine learning to detect signs of human life in disaster and emergency scenarios — collapsed buildings, fires, floods, industrial accidents.

**It works with no internet. It costs nothing. It is for everyone.**

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/Platform-Android%20%7C%20iOS-blue)](/)
[![Model](https://img.shields.io/badge/Model-ResNet38%20%2B%20Conformer%20%2B%20Whisper-orange)](/)
[![Status](https://img.shields.io/badge/Status-Phase%201%20Training-yellow)](/)

---

## 🚨 The Problem

In disaster scenarios, survivors are often trapped where visual search is impossible. Rescuers need a reliable way to detect human presence acoustically — through rubble, smoke, water, and industrial noise. Existing tools are expensive, require specialist training, or depend on network connectivity that doesn't exist in disaster zones.

AcousticRescue solves this with a phone anyone already has.

---

## 🧠 Model Architecture

```
Audio Input (3s window)
        │
        ▼
┌─────────────────┐
│  Demucs v4 ft   │  ← Source separation (isolate target signal)
└────────┬────────┘
         │
         ▼
┌─────────────────┐     ┌─────────────────┐
│  ResNet38       │     │  Whisper Tiny   │
│  (PANNs)        │     │  Voice detector │
│  Feature extrac.│     │  + transcript   │
└────────┬────────┘     └────────┬────────┘
         │                       │
         ▼                       │
┌─────────────────┐              │
│  Conformer      │              │
│  (4 blocks)     │              │
│  Temporal encod.│              │
└────────┬────────┘              │
         │                       │
         ▼                       ▼
┌─────────────────────────────────────┐
│         Fusion Engine               │
│  ResNet38 features + Whisper flag   │
└────────────────┬────────────────────┘
                 │
                 ▼
┌─────────────────────────────────────┐
│       Physics Verifier              │
│  Harmonic + formant confirmation    │
│  Rejects false positives            │
└────────────────┬────────────────────┘
                 │
                 ▼
        Detection Result
   (human / electronic / structural / fire / unknown)
   + Environment class + Confidence score
```

| Component | Role | Parameters |
|---|---|---|
| ResNet38 (PANNs) | Feature extraction — pretrained on 2M AudioSet clips | ~25M |
| Conformer (4 blocks) | Scene + temporal understanding | ~8M |
| Whisper Tiny | Voice detection + transcript | ~39M |
| Demucs v4 ft | Source separation — isolates signal from noise | ~83M |
| Physics Verifier | Harmonic/formant confirmation, false positive rejection | Rule-based |

---

## 🎯 Target Accuracy

| Scenario | Target |
|---|---|
| Clear human voice | ≥ 98% |
| Human voice in fan/industrial noise | ≥ 92% |
| Human voice near fire | ≥ 88% |
| Weak signal (low SNR — buried survivor) | ≥ 82% |
| Pure fan noise — rejected | ≥ 97% |
| Silence — rejected | ≥ 99% |

---

## 📦 Training Datasets

| Dataset | Clips | What It Covers |
|---|---|---|
| ESC-50 | 2,000 | Core environmental sound taxonomy |
| UrbanSound8K | 8,732 | Urban & industrial noise profiles |
| RAVDESS | 7,356 | Human speech across 8 emotions including fearful & distressed |
| CREMA-D | 7,442 | 91 actors, diverse demographics, 6 emotion codes |
| TESS | 2,800 | Female speech diversity |
| FSD50K | ~25,000 | 200 sound classes, massive real-world variety |
| Firearms Audio | ~3,000 | Gunshot/impact structural sounds |
| Synthetic rescue aug ×3 | ~15,000 | 8 rescue scenarios: fire, rubble, flood, cave, industrial... |
| pyroomacoustics RIR | Unlimited | Physically accurate room acoustics on every sample |
| **Total** | **~70,000+** | |

### Acoustic Augmentation — 8 Rescue Scenarios

Every training sample is augmented with physically realistic noise matching real rescue conditions:

```
fire          → crackling bursts + low-frequency rumble
outdoor       → wind (low-pass filtered noise)
industrial    → harmonic fan noise at 50/60/91/120/150 Hz
rubble        → structural creaking + random impact impulses
flood         → band-pass water noise (150–3000 Hz)
cave          → multi-reflection echo + drip sounds
night_search  → extreme attenuation (0.08–0.25x) + high background noise
general       → white noise baseline
```

Room acoustics applied via **pyroomacoustics Image Source Method** — same physics engine as Meta's SoundSpaces 2.0 — across 4 environment types (small room, large indoor, open field, fire environment).

---

## 📱 Deployment Target

| Constraint | Target |
|---|---|
| Model size (on-device) | < 80 MB |
| Inference latency | < 300ms per 3s window |
| RAM at inference | < 500 MB |
| Network requirement | **None — fully offline** |
| Platforms | Android + iOS (React Native) |
| Cost | **Free** |

---

## 🗺️ Roadmap

```
Phase 1 — Model (Current)
├── ✅ Architecture design
├── ✅ Dataset pipeline (6 datasets, 70K+ samples)
├── ✅ Training infrastructure (Kaggle P100, checkpointing, AMP)
├── 🔄 Training to target accuracy thresholds
└── ⬜ ONNX export + mobile quantization

Phase 2 — Backend
├── ⬜ FastAPI inference server (cloud-assisted, optional)
├── ⬜ ONNX Runtime Mobile integration
├── ⬜ Audio pipeline (mic → preprocessing → inference → result)
└── ⬜ Session logging + offline/online switching

Phase 3 — App & Brand
├── ⬜ React Native app (Android + iOS)
├── ⬜ Offline-first UI for high-stress single-hand operation
├── ⬜ App Store + Play Store submission (free)
└── ⬜ Multilingual support
```

---

## 🏗️ Repository Structure

```
AcousticRescue/
├── training/
│   ├── AcousticRescue_Kaggle_Training.ipynb   # Main training notebook
│   ├── requirements.txt
│   └── checkpoints/                            # Saved model weights
├── model/
│   ├── architecture.py                         # ResNet38 + Conformer
│   ├── augmentation.py                         # 8 rescue scenario augmentation
│   ├── dataset_collectors.py                   # All 6 dataset loaders
│   └── export_onnx.py                          # ONNX export pipeline
├── docs/
│   ├── master_plan.docx                        # Full project roadmap & budget
│   └── architecture_diagram.png
├── app/                                        # React Native (Phase 3)
└── README.md
```

---

## 🚀 Getting Started

### Training (Kaggle)

1. Fork this repository
2. Open `training/AcousticRescue_Kaggle_Training.ipynb` on Kaggle
3. Add datasets via **+ Add Input**: ESC-50, UrbanSound8K, RAVDESS, CREMA-D, TESS, FSD50K
4. Set accelerator to **GPU P100**, enable internet
5. Run All — checkpoints saved automatically to `/kaggle/working/checkpoints/`

### Local Inference (after Phase 1)

```python
from model.architecture import AcousticRescueConformer
import torch, librosa

# Load trained weights
model = AcousticRescueConformer.load('checkpoints/best_model.pt')
model.eval()

# Run inference
audio, sr = librosa.load('audio_clip.wav', sr=22050)
result = model.predict(audio)
print(result)  # {'class': 'human', 'confidence': 0.94, 'env': 'large_indoor'}
```

---

## 💡 Why Open Source & Free

Emergency tools must be accessible to everyone. A person trapped in a collapsed building does not have a subscription. A volunteer at a disaster site should not need specialist equipment.

AcousticRescue is MIT licensed. Contributions welcome.

---

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/your-feature`)
3. Commit your changes (`git commit -m 'Add your feature'`)
4. Push to the branch (`git push origin feature/your-feature`)
5. Open a Pull Request

Areas where contributions are especially welcome:
- Additional language/accent diversity in training data
- On-device inference optimisation
- React Native app (Phase 3)
- Multilingual UI

---

## 📄 License

MIT License — free to use, modify, and distribute.

---

## 👤 Author

**Nikil Basil Shibu**  
B.E. Computer Science & Engineering, Jain University, Bengaluru  
[GitHub](https://github.com/Nikilshibu) · [LinkedIn](https://linkedin.com/in/nikilbasilshibu)

---

*Built with the belief that the gap between AI that works in a lab and AI that people trust in emergencies is worth closing.*
