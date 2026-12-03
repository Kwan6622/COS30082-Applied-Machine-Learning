# Face Attendance System — Recognition, Liveness & Emotion

COS30082 Applied Machine Learning — final project (solo group "SoloBolo").
Quang Nguyen Duy — 104992981.

A real-time webcam attendance system. Every model is trained (fine-tuned) by me:

| Module                      | Model                                                               | Data                                                                                                  | Training                                  |
| --------------------------- | ------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------- | ----------------------------------------- |
| Face embedding (3 variants) | ResNet-18 (ImageNet init, stride-1 stem) → 256-d BN-neck embedding | Kaggle 11-785 HW2P2 `classification_data/train_data` (380,638 images, 4,000 IDs)                    | softmax CE / batch-hard triplet / ArcFace |
| Emotion                     | ResNet-18 classifier, 7 classes                                     | FER-2013 (28,709 / 3,589 / 3,589)                                                                     | label-smoothed, class-weighted CE         |
| Liveness (anti-spoofing)    | ResNet-18 binary classifier (real vs spoof)                         | face-crop anti-spoofing set (HF `nguyenkhoa/antispoofing`, 5 shards) + optional own webcam captures | label-smoothed, class-weighted CE         |

Verification AUC is computed on `verification_pairs_val.txt` with cosine similarity and
Euclidean distance. Results and figures are in `results/` (`summary.md`).

## Layout

```
src/common.py           backbone, GPU augmentation, image caching
src/face_data.py        loads classification_data / verification pairs
src/train_face.py       --loss ce | triplet | arcface  (+ AUC, val/test accuracy)
src/train_classifier.py --task emotion | liveness
src/evaluate.py         ROC curves, confusion matrices, picks deployed face model + threshold
src/engine.py           detection (OpenCV Haar) + the three CNNs at inference time
src/attendance.py       gallery, attendance CSV, tracker, expression challenge (innovation)
src/app.py              Tkinter GUI
src/collect_liveness.py capture own real/spoof crops to fine-tune liveness
src/download_data.py    Kaggle download helper
models/                 trained weights (*.pt) + face_config.json
results/                metrics (*.json), figures (*.png), summary.md
data/                   datasets, cache, gallery (registered people) and attendance log
```

## Setup

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python -m pip install -r requirements.txt
```

## Train and evaluate

```powershell
.\.venv\Scripts\python src\train_face.py --loss ce
.\.venv\Scripts\python src\train_face.py --loss triplet
.\.venv\Scripts\python src\train_face.py --loss arcface
.\.venv\Scripts\python src\train_classifier.py --task emotion
.\.venv\Scripts\python src\train_classifier.py --task liveness
.\.venv\Scripts\python src\evaluate.py
```

## Run the system

```powershell
.\.venv\Scripts\python src\app.py
```

* A known face shows its name (green box); an unknown face shows an orange box and, after
  2 s, a prompt to click **Register new person** (20 live frames are enrolled).
* LIVE / SPOOF and P(real) are shown for every face; spoofed faces cannot register or
  check in. The emotion is shown as an icon, a label, and a probability bar chart.
* **Innovative feature — expression challenge-response + mood analytics.** Before a
  check-in is recorded the system asks for a random expression (smile / surprised) and
  verifies the neutral→target change with the emotion CNN, which a printed photo or a
  phone replay cannot do. Each check-in stores the emotion; the panel summarises the
  team's mood for the day. Records are saved to `data/gallery/attendance_log.csv`.
* Sliders adjust the face-match and liveness thresholds live.
* **Demo reset:** under *Today's attendance*, **Delete selected record** (or the `Delete` key)
  removes the selected check-in(s) and **Reset today's log** removes all of today's check-ins,
  so the same person can check in again during a demo. Both ask for confirmation.

If the liveness model is too strict for your webcam, capture some of your own data and
retrain: `python src\collect_liveness.py real`, `python src\collect_liveness.py spoof`,
then `python src\train_classifier.py --task liveness`.
