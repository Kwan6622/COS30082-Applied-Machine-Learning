"""Draw simple emotion icons (emoticons) with Pillow, so no image assets are needed."""
from __future__ import annotations

from PIL import Image, ImageDraw

COLORS = {"angry": "#e5533d", "disgust": "#7cb342", "fear": "#8e7cc3", "happy": "#ffca28",
          "neutral": "#ffd966", "sad": "#64a0dc", "surprise": "#ffb74d"}


def emotion_icon(emotion: str, size: int = 96) -> Image.Image:
    s = size
    im = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.ellipse([2, 2, s - 3, s - 3], fill=COLORS.get(emotion, "#ffd966"), outline="#333333", width=3)
    ex, ey, er = s * 0.32, s * 0.40, s * 0.06
    k = "#333333"
    w = max(2, s // 24)
    # eyes
    if emotion == "surprise" or emotion == "fear":
        for cx in (ex, s - ex):
            d.ellipse([cx - er * 1.3, ey - er * 1.5, cx + er * 1.3, ey + er * 1.5], fill="white", outline=k, width=w)
            d.ellipse([cx - er * 0.6, ey - er * 0.6, cx + er * 0.6, ey + er * 0.6], fill=k)
    elif emotion == "happy":
        for cx in (ex, s - ex):
            d.arc([cx - er * 1.6, ey - er * 1.2, cx + er * 1.6, ey + er * 1.6], 200, 340, fill=k, width=w)
    else:
        for cx in (ex, s - ex):
            d.ellipse([cx - er, ey - er, cx + er, ey + er], fill=k)
    # brows
    if emotion == "angry":
        d.line([ex - er * 2, ey - er * 3.2, ex + er * 1.6, ey - er * 1.6], fill=k, width=w)
        d.line([s - ex + er * 2, ey - er * 3.2, s - ex - er * 1.6, ey - er * 1.6], fill=k, width=w)
    elif emotion in ("sad", "fear"):
        d.line([ex - er * 2, ey - er * 1.8, ex + er * 1.6, ey - er * 3.0], fill=k, width=w)
        d.line([s - ex + er * 2, ey - er * 1.8, s - ex - er * 1.6, ey - er * 3.0], fill=k, width=w)
    elif emotion == "disgust":
        d.line([ex - er * 2, ey - er * 2.4, ex + er * 1.6, ey - er * 2.4], fill=k, width=w)
        d.line([s - ex + er * 2, ey - er * 3.0, s - ex - er * 1.6, ey - er * 2.0], fill=k, width=w)
    # mouth
    mx0, mx1, my = s * 0.30, s * 0.70, s * 0.68
    if emotion == "happy":
        d.chord([mx0, my - s * 0.12, mx1, my + s * 0.12], 0, 180, fill="#7a2a1a", outline=k, width=w)
    elif emotion == "sad":
        d.arc([mx0, my, mx1, my + s * 0.18], 200, 340, fill=k, width=w)
    elif emotion == "angry":
        d.arc([mx0, my + s * 0.02, mx1, my + s * 0.16], 200, 340, fill=k, width=w)
    elif emotion == "surprise":
        d.ellipse([s * 0.42, my - s * 0.06, s * 0.58, my + s * 0.12], fill="#7a2a1a", outline=k, width=w)
    elif emotion == "fear":
        d.rectangle([mx0 + s * 0.04, my, mx1 - s * 0.04, my + s * 0.07], fill="white", outline=k, width=w)
    elif emotion == "disgust":
        d.line([mx0, my + s * 0.06, s * 0.5, my, mx1, my + s * 0.05], fill=k, width=w, joint="curve")
    else:  # neutral
        d.line([mx0 + s * 0.04, my + s * 0.04, mx1 - s * 0.04, my + s * 0.04], fill=k, width=w)
    return im
