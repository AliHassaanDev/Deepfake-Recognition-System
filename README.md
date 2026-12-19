# Deepfake Recognition System

An end-to-end, compression-robust multi-class deepfake video detection system powered by an **Xception + TCNSC (Two-Branch Convolutional Networks with Similarity and Classifier)** model, served through a **FastAPI** backend and an interactive **Next.js** web interface.

---

## Project Overview

Most deepfake detection models achieve high accuracy on pristine, uncompressed videos but degrade sharply when videos undergo standard social media compression (such as H.264 / JPEG compression), where compression artifacts mask manipulation traces or get misclassified as synthetic tampering.

This project adapts the **TCNSC** dual-branch methodology from binary classification into a **6-class forensic framework** capable of:
1. Distinguishing authentic (`Original`) videos from manipulated media (`REAL` vs. `FAKE`).
2. Identifying the specific manipulation technique used (`Deepfakes`, `Face2Face`, `FaceShifter`, `FaceSwap`, or `NeuralTextures`).
3. Maintaining strong detection reliability on compressed video data.

---

## Authors & Academic Context

Developed as an **Artificial Intelligence Lab (AIL)** project at the **Department of Computer Science, UET Lahore** (*Session 2024 – 2028*).

- **Supervisor:** Mam Fiza Khalid
- **Team Members:**
  - Muhammad Mutaf Akram (`2024-CS-223`)
  - Muhammad Farhan Ali (`2024-CS-186`)
  - Amaan Sabir (`2024-CS-217`)
  - Ali Hassaan (`2024-CS-212`)

---

## Architecture & Methodology

### TCNSC Dual-Branch Framework
The **Xception-TCNSC** architecture separates deepfake classification from compression-artifact mitigation using two branches with shared encoder weights:

- **Classification Branch:** Extracts forensic features from face crops and predicts the class probabilities across 6 categories.
- **Similarity Branch:** Regularizes the shared feature space by minimizing the distance between high-quality (`HQ`) facial representations and their compressed (`LQ`) counterparts ($\text{HQ Face} \approx \text{Compressed Face}$), encouraging the model to rely on intrinsic manipulation cues rather than compression noise.

The combined training objective is:

$$L_{\text{total}} = L_{\text{cls}} + \alpha L_{\text{sim}}$$

where $L_{\text{cls}}$ is the Cross-Entropy classification loss, $L_{\text{sim}}$ is the similarity loss, and $\alpha$ controls the weight of the similarity regularization branch.

### End-to-End Inference Pipeline
1. **Video Upload:** User uploads a video via the Next.js frontend to the FastAPI `/predict` endpoint.
2. **Dynamic Frame Sampling:** Frames are sampled uniformly from the uploaded video (`num_frames=10` by default).
3. **MTCNN Face Extraction:** Faces are detected, aligned, cropped (`margin = 90`), and resized to `299 x 299` pixels, then normalized with ImageNet mean/std.
4. **Xception + TCNSC Inference:** Frame tensors are passed through the trained Xception-TCNSC model to compute 6-class probabilities and binary authenticity (`fake_prob = 1 - P(Original)`).
5. **Temporal Aggregation & Verdict:** Frame-level predictions are aggregated into a final `REAL` / `FAKE` verdict, confidence score, and full multi-class probability breakdown.

---

## Dataset

Training on the full uncompressed FaceForensics++ (~2 TB) or C23 (~18 GB) video dataset was impractical under local/Kaggle compute constraints. A compact, face-cropped dataset of **30,000 images (~200 MB)** (~5 frames per video, `299 x 299` MTCNN crops) was curated across 6 balanced classes:

| Class Label | Image Count | Manipulation Type |
| :--- | :---: | :--- |
| `Original` | 5,000 | Pristine / Real |
| `Deepfakes` | 5,000 | Autoencoder Identity Swap |
| `Face2Face` | 5,000 | Expression Reenactment |
| `FaceSwap` | 5,000 | Landmark Replacement |
| `FaceShifter` | 5,000 | GAN-based Identity Transfer |
| `NeuralTextures` | 5,000 | Neural Rendering |

- **Kaggle Dataset:** [FaceForensics Face-Cropped Dataset](https://www.kaggle.com/datasets/mutafakram/faceforensics-face-cropped-dataset)

---

## Experimental Results

Evaluated on an unseen test set from the **FaceForensics++ C23** compression tier across three backbone iterations:

| Evaluation Metric | ResNet18 | EfficientNet-B0 | **Xception (Final)** |
| :--- | :---: | :---: | :---: |
| **Accuracy** | 56.07% | 78.87% | **93.31%** |
| **Precision** | 0.5326 | 0.8367 | **0.9421** |
| **Recall** | 0.9907 | 0.7173 | **0.9800** |
| **F1 Score** | 0.6928 | 0.7724 | **0.9607** |
| **Binary AUC** | 0.7853 | 0.8776 | **0.9468** |

### Final Production Model (`Xception + TCNSC`)
- **Binary Accuracy:** `93.31%`
- **Binary AUC:** `94.68%`
- **Multi-Class Accuracy:** `87.42%`
- **Multi-Class AUC:** `98.48%`

---

## Tech Stack & Project Structure

- **Backend:** Python, FastAPI, Uvicorn, PyTorch, `timm`, `facenet-pytorch` (MTCNN), OpenCV
- **Frontend:** Next.js 16, React 19, Tailwind CSS v4, Framer Motion, Lucide Icons

```text
deepfake-detection-project/
├── backend/
│   ├── app/
│   │   ├── main.py              # FastAPI app, CORS, and /predict endpoint
│   │   ├── inference.py         # Predictor orchestration & temporal aggregation
│   │   ├── model_utils.py       # Xception-TCNSC model loading & tensor utilities
│   │   └── video_utils.py       # Frame sampling & MTCNN face extraction
│   ├── artifacts/
│   │   ├── best_tcnsc_model_state_dict.pth
│   │   ├── best_tcnsc_model_config.json
│   │   ├── best_tcnsc_model_meta.json
│   │   └── class_mapping.json
│   └── requirements.txt
└── frontend/
    ├── src/
    │   ├── app/                 # Next.js App Router pages & styles
    │   ├── components/          # UploadBox, ResultCard, LoadingSpinner
    │   └── services/api.js      # Backend API client (http://127.0.0.1:8000)
    └── package.json
```

---

## Getting Started

### 1. Run the Backend (FastAPI)

Run the backend from inside the `backend/` directory so the `artifacts/` and `uploads/` paths resolve correctly:

```bash
cd backend
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux/macOS:
# source venv/bin/activate

pip install -r requirements.txt
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

- Health check: `GET http://127.0.0.1:8000/`
- Prediction endpoint: `POST http://127.0.0.1:8000/predict` (multipart form-data field `video`)

### 2. Run the Frontend (Next.js)

In a separate terminal:

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:3000` in your browser, drag and drop or browse a video file, and inspect the binary verdict and multi-class probability breakdown.

---

## Future Work

- **Temporal Feature Learning:** Move beyond frame-level spatial analysis using 3D CNNs or recurrent architectures to capture temporal inconsistencies across frames.
- **Transformer Backbones:** Evaluate Vision Transformers (`ViT`), `TimeSformer`, or `Video Swin Transformers` for global spatio-temporal context.
- **Lip-Sync & Audio Analysis:** Add cross-modal detection for audio-visual and microexpression inconsistencies.
- **Explainable AI (XAI):** Integrate Grad-CAM heatmaps into the results dashboard to visualize the facial regions driving each prediction.

---

## References

- *Detecting Compressed Deepfake Images Using Two-Branch Convolutional Networks with Similarity and Classifier* — [MDPI Symmetry (2022)](https://www.mdpi.com/2073-8994/14/12/2691)
- *A Dual-Branch Fusion Model for Deepfake Detection Using Video Frames and Microexpression Features* — [MDPI Journal of Imaging](https://www.mdpi.com/2313-433X/11/7/231)
