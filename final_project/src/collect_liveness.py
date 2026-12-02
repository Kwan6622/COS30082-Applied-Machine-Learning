"""Collect own webcam face crops for liveness fine-tuning (reduces domain gap).

    python src/collect_liveness.py real    # sit in front of the camera, move naturally
    python src/collect_liveness.py spoof   # hold a printed photo / phone showing a face

SPACE toggles recording, Q quits. Crops go to data/liveness_custom/<label>/ and are
mixed into training by train_classifier.py --task liveness.
"""
import sys
import time

import cv2

from common import DATA
from engine import expand_box


def main():
    label = sys.argv[1] if len(sys.argv) > 1 else "real"
    out = DATA / "liveness_custom" / label
    out.mkdir(parents=True, exist_ok=True)
    det = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    rec, n, last = False, len(list(out.glob("*.jpg"))), 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        faces = det.detectMultiScale(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), 1.15, 6, minSize=(80, 80))
        vis = frame.copy()
        for f in faces[:1]:
            x0, y0, x1, y1 = expand_box(f, 1.4, frame.shape)
            if rec and time.time() - last > 0.15:
                cv2.imwrite(str(out / f"{label}_{int(time.time() * 1000)}.jpg"), frame[y0:y1, x0:x1])
                n, last = n + 1, time.time()
            cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 0, 255) if rec else (0, 255, 0), 2)
        cv2.putText(vis, f"{label} | {'REC' if rec else 'paused'} | saved {n} | SPACE=rec Q=quit",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.imshow("collect", vis)
        k = cv2.waitKey(1) & 0xFF
        if k == ord(" "):
            rec = not rec
        elif k in (ord("q"), 27):
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
