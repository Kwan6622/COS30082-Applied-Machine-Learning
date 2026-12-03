"""Face Attendance System - real-time GUI (Tkinter + OpenCV).

    python src/app.py [--camera 0]

* Recognises registered people from the webcam and shows their name.
* Unknown faces trigger a registration prompt (Register button).
* Passive liveness CNN (anti-spoofing) + emotion CNN shown in real time.
* Innovative feature: expression challenge-response before attendance is recorded,
  and a daily mood summary of check-ins.
"""
from __future__ import annotations

import argparse
import time
import tkinter as tk
from tkinter import messagebox, simpledialog, ttk

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageTk

from attendance import AttendanceLog, ExpressionChallenge, Gallery, Tracker
from engine import EMOTIONS, Engine
from icons import emotion_icon

FONT_PATH = "C:/Windows/Fonts/arial.ttf"
REGISTER_FRAMES = 20


def font(sz):
    try:
        return ImageFont.truetype(FONT_PATH, sz)
    except OSError:
        return ImageFont.load_default()


class App:
    def __init__(self, root: tk.Tk, camera: int):
        self.root = root
        root.title("Face Attendance System - Recognition | Liveness | Emotion")
        root.configure(bg="#1e1f24")
        self.engine = Engine()
        self.gallery = Gallery()
        self.log = AttendanceLog()
        self.tracker = Tracker()
        self.challenge = ExpressionChallenge()
        self.cap = cv2.VideoCapture(camera, cv2.CAP_DSHOW)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.reg_name, self.reg_embs = None, []
        self.message, self.message_until = "", 0.0
        self.fps = 0.0
        self.icons = {e: ImageTk.PhotoImage(emotion_icon(e, 88)) for e in EMOTIONS}
        self._build_ui()
        self._refresh_log()
        self.loop()

    # ------------------------------------------------------------------ UI
    def _build_ui(self):
        st = ttk.Style()
        st.theme_use("clam")
        bg, fg = "#1e1f24", "#e8e8e8"
        st.configure("TFrame", background=bg)
        st.configure("TLabel", background=bg, foreground=fg, font=("Segoe UI", 10))
        st.configure("H.TLabel", font=("Segoe UI", 20, "bold"))
        st.configure("S.TLabel", font=("Segoe UI", 12, "bold"))
        st.configure("TCheckbutton", background=bg, foreground=fg)
        st.configure("Treeview", rowheight=22)

        main = ttk.Frame(self.root, padding=8)
        main.pack(fill="both", expand=True)
        self.video = tk.Label(main, bg="black")
        self.video.grid(row=0, column=0, sticky="n")

        side = ttk.Frame(main, padding=(12, 0))
        side.grid(row=0, column=1, rowspan=2, sticky="nsew")
        ttk.Label(side, text="IDENTITY").pack(anchor="w")
        self.lbl_name = ttk.Label(side, text="-", style="H.TLabel")
        self.lbl_name.pack(anchor="w")
        self.lbl_sim = ttk.Label(side, text="similarity: -")
        self.lbl_sim.pack(anchor="w", pady=(0, 8))

        ttk.Label(side, text="LIVENESS (anti-spoofing)").pack(anchor="w")
        self.lbl_live = tk.Label(side, text="-", font=("Segoe UI", 14, "bold"), bg="#444", fg="white",
                                 width=22)
        self.lbl_live.pack(anchor="w", pady=(0, 8))

        ttk.Label(side, text="EMOTION").pack(anchor="w")
        ef = ttk.Frame(side)
        ef.pack(anchor="w", fill="x")
        self.lbl_icon = tk.Label(ef, bg="#1e1f24")
        self.lbl_icon.pack(side="left")
        self.lbl_emo = ttk.Label(ef, text="-", style="S.TLabel")
        self.lbl_emo.pack(side="left", padx=8)
        self.emo_canvas = tk.Canvas(side, width=300, height=7 * 17, bg="#1e1f24", highlightthickness=0)
        self.emo_canvas.pack(anchor="w", pady=(4, 8))

        self.lbl_prompt = tk.Label(side, text="", font=("Segoe UI", 12, "bold"), bg="#1e1f24",
                                   fg="#ffcc00", wraplength=300, justify="left")
        self.lbl_prompt.pack(anchor="w", pady=4)

        bf = ttk.Frame(side)
        bf.pack(anchor="w", fill="x", pady=4)
        self.btn_reg = tk.Button(bf, text="Register new person", command=self.start_register,
                                 bg="#2d6cdf", fg="white", relief="flat", padx=8, pady=4)
        self.btn_reg.pack(side="left")
        tk.Button(bf, text="Delete person", command=self.delete_person, relief="flat",
                  padx=8, pady=4).pack(side="left", padx=6)

        self.var_chal = tk.BooleanVar(value=True)
        ttk.Checkbutton(side, text="Require expression challenge (anti-proxy)",
                        variable=self.var_chal).pack(anchor="w")
        self.var_thr = tk.DoubleVar(value=self.engine.threshold)
        self.var_live = tk.DoubleVar(value=0.4)
        for txt, var, lo, hi in (("Face match threshold (cosine)", self.var_thr, 0.1, 0.9),
                                 ("Liveness threshold P(real)", self.var_live, 0.05, 0.95)):
            ttk.Label(side, text=txt).pack(anchor="w", pady=(6, 0))
            tk.Scale(side, variable=var, from_=lo, to=hi, resolution=0.01, orient="horizontal",
                     length=300, bg="#1e1f24", fg="white", highlightthickness=0).pack(anchor="w")
        self.lbl_model = ttk.Label(side, text=f"face model: {self.engine.face_model_name} | "
                                              f"registered: {len(self.gallery.embs)}")
        self.lbl_model.pack(anchor="w", pady=(6, 0))

        bottom = ttk.Frame(main)
        bottom.grid(row=1, column=0, sticky="nw", pady=(8, 0))
        ttk.Label(bottom, text="TODAY'S ATTENDANCE", style="S.TLabel").pack(anchor="w")
        cols = ("time", "name", "emotion", "live", "challenge")
        self.tree = ttk.Treeview(bottom, columns=cols, show="headings", height=5)
        for c, w in zip(cols, (90, 200, 110, 90, 110)):
            self.tree.heading(c, text=c)
            self.tree.column(c, width=w, anchor="center")
        self.tree.pack(anchor="w")
        self.tree.bind("<Delete>", lambda _e: self.delete_selected_log())
        lf = ttk.Frame(bottom)
        lf.pack(anchor="w", pady=(4, 0))
        for txt, cmd in (("Delete selected record", self.delete_selected_log),
                         ("Reset today's log", self.clear_today_log)):
            tk.Button(lf, text=txt, command=cmd, bg="#c0392b", fg="white", relief="flat",
                      padx=8, pady=3).pack(side="left", padx=(0, 6))
        self.lbl_mood = ttk.Label(bottom, text="", wraplength=620, justify="left")
        self.lbl_mood.pack(anchor="w", pady=4)

    def _refresh_log(self):
        self.tree.delete(*self.tree.get_children())
        self.tree_keys = {}
        for r in reversed(self.log.today()):
            iid = self.tree.insert("", "end", values=(r["time"], r["name"], r["emotion"], r["live_score"],
                                                      r["challenge"]))
            self.tree_keys[iid] = (r["date"], r["time"], r["name"])
        mood = self.log.mood_summary()
        n = sum(mood.values())
        if n:
            parts = ", ".join(f"{k} {100 * v / n:.0f}%" for k, v in mood.most_common())
            pos = (mood.get("happy", 0) + mood.get("surprise", 0) + mood.get("neutral", 0)) / n
            self.lbl_mood.config(text=f"Team mood today ({n} check-ins): {parts}\n"
                                      f"Positive/neutral share: {100 * pos:.0f}%")
        else:
            self.lbl_mood.config(text="No check-ins yet today.")
        self.lbl_model.config(text=f"face model: {self.engine.face_model_name} | "
                                   f"registered: {len(self.gallery.embs)}")

    def flash(self, msg, secs=3.0):
        self.message, self.message_until = msg, time.time() + secs

    # ------------------------------------------------------------- actions
    def start_register(self):
        name = simpledialog.askstring("Register", "Employee name:", parent=self.root)
        if not name:
            return
        name = name.strip()
        if name in self.gallery.embs and not messagebox.askyesno(
                "Register", f"{name} exists. Add more samples to this identity?"):
            return
        self.reg_name, self.reg_embs = name, []
        self.challenge.reset()

    def delete_person(self):
        name = simpledialog.askstring("Delete", "Name to delete:", parent=self.root)
        if name and name in self.gallery.embs:
            self.gallery.remove(name)
            self.flash(f"Deleted {name}")
            self._refresh_log()

    def _after_log_delete(self, n, what):
        # forget the current face so a person whose record was removed can check in again at once
        self.tracker = Tracker()
        self.challenge.reset()
        self._refresh_log()
        self.flash(f"Deleted {n} record(s) {what} - can check in again")

    def delete_selected_log(self):
        sel = [self.tree_keys[i] for i in self.tree.selection() if i in self.tree_keys]
        if not sel:
            messagebox.showinfo("Delete record", "Select one or more rows in TODAY'S ATTENDANCE first.",
                                parent=self.root)
            return
        names = ", ".join(sorted({k[2] for k in sel}))
        if messagebox.askyesno("Delete record", f"Delete {len(sel)} attendance record(s) of {names}?",
                               parent=self.root):
            self._after_log_delete(self.log.delete(sel), f"of {names}")

    def clear_today_log(self):
        n = len(self.log.today())
        if not n:
            messagebox.showinfo("Reset log", "There are no check-ins today.", parent=self.root)
            return
        if messagebox.askyesno("Reset log", f"Delete all {n} check-in(s) recorded today?\n"
                                            "Everyone will be able to check in again.", parent=self.root):
            self._after_log_delete(self.log.clear_today(), "for today")

    # ---------------------------------------------------------------- loop
    def loop(self):
        t0 = time.time()
        try:
            self._step()
        except Exception as e:  # never let one bad frame stop the video loop
            print("frame error:", repr(e))
        dt = time.time() - t0
        self.fps = 0.9 * self.fps + 0.1 / max(dt, 1e-3)
        self.root.after(max(1, int(33 - dt * 1000)), self.loop)

    def _step(self):
        ok, frame = self.cap.read()
        if not ok:
            return
        frame = cv2.flip(frame, 1)
        results = self.engine.process(frame)
        thr, live_thr = self.var_thr.get(), self.var_live.get()
        for r in results:
            r.name, r.similarity = self.gallery.match(r.embedding, thr)
        main = results[0] if results else None
        if main:
            self.tracker.update(main)
        self._logic(main, live_thr)
        self._draw(frame, results, live_thr)
        self._update_panel(main, live_thr)

    def _logic(self, main, live_thr):
        tr = self.tracker
        prompt = ""
        if self.reg_name:  # ---------------- registration mode
            if main is None:
                prompt = f"Registering {self.reg_name}: look at the camera"
            elif main.live_prob < live_thr:
                prompt = "Registration paused: face looks SPOOFED"
            else:
                self.reg_embs.append(main.embedding)
                prompt = f"Registering {self.reg_name}: {len(self.reg_embs)}/{REGISTER_FRAMES} " \
                         "(turn your head slightly)"
                if len(self.reg_embs) >= REGISTER_FRAMES:
                    self.gallery.add(self.reg_name, self.reg_embs)
                    self.flash(f"Registered {self.reg_name}")
                    self.reg_name, self.reg_embs = None, []
                    self.tracker = Tracker()
                    self._refresh_log()
        elif main is not None and tr.stable:
            name, live = tr.name, tr.live_score
            if live < live_thr:
                prompt = "Spoof suspected - attendance blocked"
                self.challenge.reset()
            elif name == "Unknown":
                if tr.unknown_for() > 2.0:
                    prompt = "Face not recognised. Click 'Register new person' to add a new identity."
            elif self.log.checked_in_today(name):
                prompt = f"{name} already checked in today."
            elif self.var_chal.get():
                if not self.challenge.active and self.challenge.result is None:
                    self.challenge.start()
                res = self.challenge.update(tr.emotion_probs, EMOTIONS)
                if res == "passed":
                    self._record(name, "passed")
                elif res == "failed":
                    prompt = "Challenge failed - try again"
                    self.challenge.reset()
                else:
                    prompt = f"{name}: {self.challenge.prompt}"
            else:
                self._record(name, "off")
        elif main is None:
            self.challenge.reset()
        if time.time() < self.message_until:
            prompt = self.message
        self.lbl_prompt.config(text=prompt)
        self.btn_reg.config(bg="#ff8c1a" if "not recognised" in prompt else "#2d6cdf")

    def _record(self, name, challenge):
        emo = EMOTIONS[int(self.tracker.emotion_probs.argmax())]
        self.log.record(name, emo, self.tracker.live_score, float(np.mean(self.tracker.sims)), challenge)
        self.challenge.reset()
        self.flash(f"Attendance recorded: {name} ({emo})", 4)
        self._refresh_log()

    def _draw(self, frame, results, live_thr):
        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        d = ImageDraw.Draw(img)
        f = font(18)
        for i, r in enumerate(results):
            x, y, w, h = r.box
            live = (self.tracker.live_score if i == 0 else r.live_prob) >= live_thr
            name = self.tracker.name if i == 0 else r.name
            col = (220, 50, 50) if not live else ((40, 200, 90) if name != "Unknown" else (255, 170, 0))
            d.rectangle([x, y, x + w, y + h], outline=col, width=3)
            label = f"{name}  {'LIVE' if live else 'SPOOF'}  {r.emotion}"
            tw = d.textlength(label, font=f)
            d.rectangle([x, y - 24, x + tw + 8, y], fill=col)
            d.text((x + 4, y - 22), label, fill="white", font=f)
        d.text((8, 8), f"{self.fps:.0f} FPS", fill=(255, 255, 0), font=font(14))
        self._photo = ImageTk.PhotoImage(img)
        self.video.config(image=self._photo)

    def _update_panel(self, main, live_thr):
        if main is None:
            self.lbl_name.config(text="-")
            self.lbl_sim.config(text="no face")
            self.lbl_live.config(text="-", bg="#444")
            return
        tr = self.tracker
        self.lbl_name.config(text=tr.name)
        self.lbl_sim.config(text=f"similarity: {main.similarity:.2f}  (best match, cosine)")
        ls = tr.live_score
        self.lbl_live.config(text=f"{'LIVE' if ls >= live_thr else 'SPOOF'}  P(real)={ls:.2f}",
                             bg="#2e9e5b" if ls >= live_thr else "#d0342c")
        p = tr.emotion_probs if tr.emotion_probs is not None else main.emotion_probs
        emo = EMOTIONS[int(p.argmax())]
        self.lbl_icon.config(image=self.icons[emo])
        self.lbl_emo.config(text=f"{emo.upper()}  {p.max() * 100:.0f}%")
        c = self.emo_canvas
        c.delete("all")
        for i, (e, v) in enumerate(zip(EMOTIONS, p)):
            yy = i * 17
            c.create_text(2, yy + 8, text=e, anchor="w", fill="#ccc", font=("Segoe UI", 9))
            c.create_rectangle(70, yy + 3, 70 + 220 * v, yy + 14,
                               fill="#ffca28" if e == emo else "#5a6b85", width=0)

    def close(self):
        self.cap.release()
        self.root.destroy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    args = ap.parse_args()
    root = tk.Tk()
    app = App(root, args.camera)
    root.protocol("WM_DELETE_WINDOW", app.close)
    root.mainloop()


if __name__ == "__main__":
    main()
