"""Face gallery (registered employees), attendance log and the innovative features:

1. Expression challenge-response liveness ("anti-proxy check"): before attendance is
   recorded, the system asks the person to perform a random expression (smile / look
   surprised) and verifies the *change* of expression with our own emotion model.
   A printed photo or a still image on a phone cannot change expression, so this
   complements the passive (texture-based) liveness CNN.
2. Mood analytics: every check-in stores the dominant emotion, and the GUI summarises
   the team's mood distribution for the day (workplace sentiment insight).
"""
from __future__ import annotations

import csv
import json
import random
import time
from collections import Counter, deque
from datetime import datetime
from pathlib import Path

import numpy as np

from common import DATA

GALLERY_FILE = DATA / "gallery" / "gallery.npz"
LOG_FILE = DATA / "gallery" / "attendance_log.csv"


class Gallery:
    """name -> set of L2-normalised embeddings; matching by cosine similarity."""

    def __init__(self, path: Path = GALLERY_FILE):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.embs: dict[str, np.ndarray] = {}
        if path.exists():
            d = np.load(path, allow_pickle=False)
            names = json.loads(str(d["names"]))
            for i, n in enumerate(names):
                self.embs[n] = d[f"e{i}"]

    def save(self):
        names = list(self.embs)
        np.savez(self.path, names=json.dumps(names),
                 **{f"e{i}": self.embs[n] for i, n in enumerate(names)})

    def add(self, name: str, embeddings: list[np.ndarray]):
        e = np.stack(embeddings)
        self.embs[name] = np.concatenate([self.embs[name], e]) if name in self.embs else e
        self.save()

    def remove(self, name: str):
        self.embs.pop(name, None)
        self.save()

    def match(self, emb: np.ndarray, threshold: float):
        """Best (name, score). Score = mean of the top-3 cosine similarities to that person."""
        best, best_s = "Unknown", -1.0
        for n, E in self.embs.items():
            s = E @ emb
            s = float(np.sort(s)[-3:].mean())
            if s > best_s:
                best, best_s = n, s
        return (best if best_s >= threshold else "Unknown"), best_s


class AttendanceLog:
    FIELDS = ["date", "time", "name", "emotion", "live_score", "similarity", "challenge"]

    def __init__(self, path: Path = LOG_FILE):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            with open(path, "w", newline="", encoding="utf-8-sig") as f:
                csv.writer(f).writerow(self.FIELDS)

    def rows(self):
        with open(self.path, newline="", encoding="utf-8-sig") as f:
            return list(csv.DictReader(f))

    def today(self):
        d = datetime.now().strftime("%Y-%m-%d")
        return [r for r in self.rows() if r["date"] == d]

    def checked_in_today(self, name):
        return any(r["name"] == name for r in self.today())

    def record(self, name, emotion, live, sim, challenge):
        now = datetime.now()
        with open(self.path, "a", newline="", encoding="utf-8-sig") as f:
            csv.writer(f).writerow([now.strftime("%Y-%m-%d"), now.strftime("%H:%M:%S"), name,
                                    emotion, f"{live:.3f}", f"{sim:.3f}", challenge])

    def _write(self, rows):
        with open(self.path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=self.FIELDS, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)

    def delete(self, keys):
        """Delete records identified by (date, time, name) keys (demo / admin correction).
        Returns how many rows were removed."""
        keys = {tuple(k) for k in keys}
        rows = self.rows()
        keep = [r for r in rows if (r["date"], r["time"], r["name"]) not in keys]
        self._write(keep)
        return len(rows) - len(keep)

    def clear_today(self, name=None):
        """Delete today's records (all of them, or only one person's) so they can check in again."""
        d = datetime.now().strftime("%Y-%m-%d")
        rows = self.rows()
        keep = [r for r in rows if not (r["date"] == d and (name is None or r["name"] == name))]
        self._write(keep)
        return len(rows) - len(keep)

    def mood_summary(self):
        return Counter(r["emotion"] for r in self.today())


class Tracker:
    """Temporal smoothing of the largest face: identity votes, mean liveness, emotion."""

    def __init__(self, n=12):
        self.names = deque(maxlen=n)
        self.live = deque(maxlen=n)
        self.emo = deque(maxlen=6)
        self.sims = deque(maxlen=n)
        self.last_seen = 0.0
        self.first_seen = time.time()

    def update(self, r):
        if time.time() - self.last_seen > 1.5:  # face left the frame -> reset
            self.__init__(self.names.maxlen)
        self.last_seen = time.time()
        self.names.append(r.name)
        self.live.append(r.live_prob)
        self.emo.append(r.emotion_probs)
        self.sims.append(r.similarity)

    @property
    def name(self):
        if not self.names:
            return "Unknown"
        n, c = Counter(self.names).most_common(1)[0]
        return n if c >= max(3, len(self.names) // 2) else "Unknown"

    @property
    def live_score(self):
        return float(np.mean(self.live)) if self.live else 0.0

    @property
    def emotion_probs(self):
        return np.mean(self.emo, 0) if self.emo else None

    @property
    def stable(self):
        return len(self.names) >= self.names.maxlen // 2

    def unknown_for(self):
        return time.time() - self.first_seen if self.name == "Unknown" else 0.0


class ExpressionChallenge:
    """Random expression challenge verified by the emotion model (innovative feature)."""

    TASKS = {"happy": "Please SMILE :)", "surprise": "Please look SURPRISED :O"}

    def __init__(self, timeout=6.0, hold_frames=4, threshold=0.5):
        self.timeout, self.hold, self.thr = timeout, hold_frames, threshold
        self.reset()

    def reset(self):
        self.active = False
        self.target = None
        self.baseline_ok = False
        self.count = 0
        self.t0 = 0.0
        self.result = None  # None / "passed" / "failed"

    def start(self):
        self.reset()
        self.active = True
        self.target = random.choice(list(self.TASKS))
        self.t0 = time.time()

    @property
    def prompt(self):
        if not self.active:
            return ""
        if not self.baseline_ok:
            return "Keep a neutral face..."
        left = max(0, self.timeout - (time.time() - self.t0))
        return f"{self.TASKS[self.target]}  ({left:.0f}s)"

    def update(self, probs, emotions):
        """Feed per-frame emotion probabilities. Requires neutral->target transition."""
        if not self.active:
            return self.result
        p = dict(zip(emotions, probs))
        if not self.baseline_ok:
            # the target expression must NOT already be present (defeats a smiling photo)
            if p[self.target] < 0.3:
                self.baseline_ok = True
                self.t0 = time.time()
            elif time.time() - self.t0 > self.timeout:
                self.active, self.result = False, "failed"
            return self.result
        self.count = self.count + 1 if p[self.target] >= self.thr else 0
        if self.count >= self.hold:
            self.active, self.result = False, "passed"
        elif time.time() - self.t0 > self.timeout:
            self.active, self.result = False, "failed"
        return self.result
