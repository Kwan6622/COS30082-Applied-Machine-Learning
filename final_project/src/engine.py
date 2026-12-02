"""Inference engine used by the GUI: detection, embedding, liveness and emotion."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import torch

from common import DEVICE, MODELS, Classifier, EmbeddingNet, preprocess_face

EMOTIONS = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]


@dataclass
class FaceResult:
    box: tuple                      # x, y, w, h in frame coordinates
    embedding: np.ndarray           # L2-normalised
    live_prob: float                # P(real)
    emotion_probs: np.ndarray       # over EMOTIONS
    name: str = "Unknown"
    similarity: float = 0.0
    extra: dict = field(default_factory=dict)

    @property
    def emotion(self) -> str:
        return EMOTIONS[int(self.emotion_probs.argmax())]


def expand_box(box, scale, shape):
    x, y, w, h = box
    cx, cy = x + w / 2, y + h / 2
    s = max(w, h) * scale
    x0, y0 = int(max(0, cx - s / 2)), int(max(0, cy - s / 2))
    x1, y1 = int(min(shape[1], cx + s / 2)), int(min(shape[0], cy + s / 2))
    return x0, y0, x1, y1


class Engine:
    def __init__(self, models_dir: Path = MODELS):
        cfg_file = models_dir / "face_config.json"
        cfg = json.loads(cfg_file.read_text()) if cfg_file.exists() else {}
        self.face_model_name = cfg.get("best_model", "face_arcface")
        self.threshold = float(cfg.get("threshold", 0.45))
        ck = torch.load(models_dir / f"{self.face_model_name}.pt", map_location=DEVICE)
        self.face = EmbeddingNet(ck["emb"], pretrained=False).to(DEVICE).eval()
        self.face.load_state_dict(ck["model"])

        self.emotion, self.emo_size, self.emo_gray = self._load_cls(models_dir / "emotion.pt")
        self.live, self.live_size, _ = self._load_cls(models_dir / "liveness.pt")
        self.live_real_idx = 1  # classes = ["spoof", "real"]

        casc = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        self.detector = cv2.CascadeClassifier(str(casc))

    @staticmethod
    def _load_cls(path: Path):
        ck = torch.load(path, map_location=DEVICE)
        m = Classifier(len(ck["classes"]), pretrained=False).to(DEVICE).eval()
        m.load_state_dict(ck["model"])
        return m, ck["size"], ck.get("gray", False)

    def detect(self, frame, min_size=80):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, None, fx=0.5, fy=0.5)
        faces = self.detector.detectMultiScale(small, scaleFactor=1.1, minNeighbors=5,
                                               minSize=(min_size // 2, min_size // 2))
        return [tuple(int(v * 2) for v in f) for f in faces]

    @torch.no_grad()
    def analyse(self, frame, box) -> FaceResult:
        def crop(scale):
            x0, y0, x1, y1 = expand_box(box, scale, frame.shape)
            return frame[y0:y1, x0:x1]

        xf = preprocess_face(crop(1.3), 64)
        e = (self.face(xf) + self.face(xf.flip(3))).float()
        e = torch.nn.functional.normalize(e, dim=1)[0].cpu().numpy()

        xe = preprocess_face(crop(1.05), self.emo_size, gray=self.emo_gray)
        pe = (self.emotion(xe).softmax(1) + self.emotion(xe.flip(3)).softmax(1))[0] / 2

        xl = preprocess_face(crop(1.4), self.live_size)
        pl = self.live(xl).softmax(1)[0, self.live_real_idx].item()
        return FaceResult(box, e, float(pl), pe.float().cpu().numpy())

    def process(self, frame):
        boxes = self.detect(frame)
        boxes = sorted(boxes, key=lambda b: -b[2] * b[3])[:3]  # three largest faces
        return [self.analyse(frame, b) for b in boxes]
