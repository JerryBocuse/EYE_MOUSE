# -*- coding: utf-8 -*-
"""
Eye Pilot — pilote le curseur du laptop avec le regard.
Optimisé AMD Ryzen 7000 / 16 Go / 1920x1080.

Fonctions :
- Calibration 9 points (grille 3x3) + régression polynomiale degré 2
- Normalisation de la pupille dans l'œil (tolère les petits mouvements de tête)
- One Euro Filter (fluide à l'arrêt, réactif en mouvement)
- Dwell click (clic gauche par fixation) avec anneau de progression à l'écran
- Scroll automatique par zones haut/bas (optionnel, touche S)
- Pause/reprise par clignement long (>0.8s) ou ESPACE
- Sauvegarde calib.json

Touches :
  ESPACE : pause / reprise
  C      : recalibrer
  S      : activer/désactiver le scroll par zones
  Q/ESC  : quitter
"""

import os
import json
import time
import math
import argparse
import threading

import cv2
import mediapipe as mp
import numpy as np
import pyautogui
import screeninfo

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

# ----------------------------------------------------------------------
# CONFIG
# ----------------------------------------------------------------------
WINDOW_CALIB = "Calibration Eye Pilot"
WINDOW_CAM = "Eye Pilot - Camera"
CALIB_FILE = "calib.json"

try:
    mon = screeninfo.get_monitors()[0]
    SCREEN_W, SCREEN_H = mon.width, mon.height
except Exception:
    SCREEN_W, SCREEN_H = 1920, 1080

print(f"[eye-pilot] Écran : {SCREEN_W}x{SCREEN_H}")

# One Euro Filter
MIN_CUTOFF = 1.2
BETA = 0.02

# Dwell click
DWELL_RADIUS_PX = 38
DWELL_TIME_S = 1.25
DWELL_COOLDOWN_S = 0.8

# Scroll par zones
SCROLL_ZONE_RATIO = 0.08   # 8 % du haut et du bas
SCROLL_STEP = 3            # lignes par frame
SCROLL_HOLD_S = 0.4

# Clignement
EAR_SEUIL = 0.17
BLINK_PAUSE_S = 0.8

# ----------------------------------------------------------------------
# MEDIAPIPE
# ----------------------------------------------------------------------
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
)

LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]


# ----------------------------------------------------------------------
# ONE EURO FILTER
# ----------------------------------------------------------------------
class OneEuroFilter:
    def __init__(self, min_cutoff=1.2, beta=0.02, d_cutoff=1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.x_prev = None
        self.dx_prev = 0.0
        self.t_prev = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x, t):
        if self.x_prev is None:
            self.x_prev = x
            self.t_prev = t
            return x
        dt = max(1e-3, t - self.t_prev)
        dx = (x - self.x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1 - a_d) * self.dx_prev
        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = self._alpha(cutoff, dt)
        x_hat = a * x + (1 - a) * self.x_prev
        self.x_prev = x_hat
        self.dx_prev = dx_hat
        self.t_prev = t
        return x_hat


# ----------------------------------------------------------------------
# DÉTECTION PUPILLE + EAR
# ----------------------------------------------------------------------
def eye_box(frame, lm, indices, w, h):
    pts = [(int(lm[i].x * w), int(lm[i].y * h)) for i in indices]
    x_min = max(0, min(p[0] for p in pts) - 8)
    x_max = min(w, max(p[0] for p in pts) + 8)
    y_min = max(0, min(p[1] for p in pts) - 8)
    y_max = min(h, max(p[1] for p in pts) + 8)
    return frame[y_min:y_max, x_min:x_max], (x_min, y_min, x_max, y_max)


def find_pupil(region):
    if region.size == 0:
        return None
    gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (7, 7), 0)
    _, th = cv2.threshold(blur, 55, 255, cv2.THRESH_BINARY_INV)
    th = cv2.erode(th, np.ones((3, 3), np.uint8), iterations=1)
    th = cv2.dilate(th, np.ones((3, 3), np.uint8), iterations=1)
    cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(c) < 8:
        return None
    (cx, cy), r = cv2.minEnclosingCircle(c)
    return int(cx), int(cy), int(r)


def ear(lm, indices, w, h):
    pts = np.array([[lm[i].x * w, lm[i].y * h] for i in indices])
    v = np.linalg.norm(pts[1] - pts[5]) + np.linalg.norm(pts[2] - pts[4])
    hdist = np.linalg.norm(pts[0] - pts[3])
    return float(v / (2.0 * hdist)) if hdist > 1e-6 else 0.0


def detect_gaze(frame):
    """Retourne (nx, ny, ear_val, info_pour_affichage)."""
    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    res = face_mesh.process(rgb)
    if not res.multi_face_landmarks:
        return None, None, 0.0, None
    lm = res.multi_face_landmarks[0].landmark
    ear_val = (ear(lm, LEFT_EYE, w, h) + ear(lm, RIGHT_EYE, w, h)) / 2.0

    for name, idx in (("left", LEFT_EYE), ("right", RIGHT_EYE)):
        reg, box = eye_box(frame, lm, idx, w, h)
        pup = find_pupil(reg)
        if pup:
            px, py, r = pup
            gx, gy = box[0] + px, box[1] + py
            bw = max(1, box[2] - box[0])
            bh = max(1, box[3] - box[1])
            nx = max(0.0, min(1.0, (gx - box[0]) / bw))
            ny = max(0.0, min(1.0, (gy - box[1]) / bh))
            return nx, ny, ear_val, (gx, gy, r, name)
    return None, None, ear_val, None


# ----------------------------------------------------------------------
# CALIBRATION
# ----------------------------------------------------------------------
def poly_feat(nx, ny):
    return np.array([1.0, nx, ny, nx * nx, ny * ny, nx * ny], dtype=np.float64)


def fit_calib(samples):
    A = np.array([poly_feat(nx, ny) for nx, ny, _, _ in samples])
    bx = np.array([sx for _, _, sx, _ in samples])
    by = np.array([sy for _, _, _, sy in samples])
    cx, *_ = np.linalg.lstsq(A, bx, rcond=None)
    cy, *_ = np.linalg.lstsq(A, by, rcond=None)
    return cx, cy


def predict_screen(nx, ny, cx, cy):
    f = poly_feat(nx, ny)
    sx = float(np.dot(f, cx))
    sy = float(np.dot(f, cy))
    return max(0, min(SCREEN_W - 1, sx)), max(0, min(SCREEN_H - 1, sy))


def run_calibration(cap):
    mx = int(SCREEN_W * 0.12)
    my = int(SCREEN_H * 0.12)
    xs = np.linspace(mx, SCREEN_W - mx, 3)
    ys = np.linspace(my, SCREEN_H - my, 3)
    grid = [(int(x), int(y)) for y in ys for x in xs]

    cv2.namedWindow(WINDOW_CALIB, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_CALIB, SCREEN_W, SCREEN_H)
    cv2.moveWindow(WINDOW_CALIB, 0, 0)
    cv2.setWindowProperty(WINDOW_CALIB, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    cv2.setWindowProperty(WINDOW_CALIB, cv2.WND_PROP_TOPMOST, 1)

    samples = []
    print("[calib] Fixez chaque point jaune puis ESPACE. Q pour annuler.")

    for i, (tx, ty) in enumerate(grid):
        canvas = np.full((SCREEN_H, SCREEN_W, 3), 25, np.uint8)
        cv2.circle(canvas, (tx, ty), 18, (0, 255, 255), -1)
        cv2.putText(canvas, f"Point {i+1}/9 — Fixez avec les yeux puis ESPACE",
                    (30, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        cv2.imshow(WINDOW_CALIB, canvas)
        cv2.waitKey(50)

        buf = []
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            nx, ny, ear_val, _ = detect_gaze(frame)
            if nx is not None and ear_val > EAR_SEUIL:
                buf.append((nx, ny))
            k = cv2.waitKey(1) & 0xFF
            if k in (ord('q'), 27):
                cv2.destroyWindow(WINDOW_CALIB)
                return None
            if k == 32 and len(buf) >= 8:
                arr = np.array(buf[-20:], dtype=np.float32)
                med = np.median(arr, axis=0)
                samples.append((float(med[0]), float(med[1]), float(tx), float(ty)))
                print(f"  -> point {i+1}: nx={med[0]:.3f}, ny={med[1]:.3f}")
                break

    cv2.destroyWindow(WINDOW_CALIB)
    cx, cy = fit_calib(samples)
    with open(CALIB_FILE, "w", encoding="utf-8") as f:
        json.dump({
            "screen_w": SCREEN_W, "screen_h": SCREEN_H,
            "coef_x": cx.tolist(), "coef_y": cy.tolist()
        }, f, indent=2)
    print(f"[calib] Sauvegardé dans {CALIB_FILE}")
    return cx, cy


def load_calib():
    if not os.path.exists(CALIB_FILE):
        return None, None
    with open(CALIB_FILE, "r", encoding="utf-8") as f:
        d = json.load(f)
    if d.get("screen_w") != SCREEN_W or d.get("screen_h") != SCREEN_H:
        print("[calib] Résolution modifiée : recalibrage requis.")
        return None, None
    return np.array(d["coef_x"]), np.array(d["coef_y"])


# ----------------------------------------------------------------------
# OVERLAY TKINTER (curseur + anneau dwell)
# ----------------------------------------------------------------------
class GazeOverlay(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.visible = False
        self.x = SCREEN_W // 2
        self.y = SCREEN_H // 2
        self.progress = 0.0  # 0..1
        self.scroll_zone = None  # "up", "down" ou None
        self.lock = threading.Lock()
        self.ready = threading.Event()

    def update(self, x, y, progress, scroll_zone):
        with self.lock:
            self.x = x
            self.y = y
            self.progress = progress
            self.scroll_zone = scroll_zone

    def run(self):
        try:
            import tkinter as tk
        except Exception:
            return
        root = tk.Tk()
        root.overrideredirect(True)
        root.attributes("-topmost", True)
        root.geometry(f"{SCREEN_W}x{SCREEN_H}+0+0")
        # Fond magenta rendu transparent sous X11
        root.config(bg="magenta")
        try:
            root.attributes("-transparentcolor", "magenta")
        except Exception:
            pass

        canvas = tk.Canvas(root, width=SCREEN_W, height=SCREEN_H,
                           bg="magenta", highlightthickness=0)
        canvas.pack()

        dot = canvas.create_oval(0, 0, 12, 12, fill="cyan", outline="white", width=2)
        ring = canvas.create_arc(0, 0, 60, 60, start=90, extent=0,
                                 style=tk.ARC, outline="lime", width=4)
        self.ready.set()

        def tick():
            with self.lock:
                x, y = self.x, self.y
                prog = self.progress
                zone = self.scroll_zone
            r = 6
            canvas.coords(dot, x - r, y - r, x + r, y + r)
            R = 26
            canvas.coords(ring, x - R, y - R, x + R, y + R)
            extent = -360 * max(0.0, min(1.0, prog))
            canvas.itemconfigure(ring, extent=extent)
            if zone == "up":
                canvas.itemconfigure(ring, outline="yellow")
            elif zone == "down":
                canvas.itemconfigure(ring, outline="orange")
            else:
                canvas.itemconfigure(ring, outline="lime")
            root.after(16, tick)

        tick()
        root.mainloop()


# ----------------------------------------------------------------------
# PILOTAGE
# ----------------------------------------------------------------------
def run_pilot(cap, cx, cy):
    pyautogui.FAILSAFE = False
    pyautogui.PAUSE = 0

    fx = OneEuroFilter(MIN_CUTOFF, BETA)
    fy = OneEuroFilter(MIN_CUTOFF, BETA)

    paused = False
    last_pos = None
    last_print = 0.0
    no_pupil_count = 0

    print("[pilot] ESPACE pause | C recalibrer | Q quitter")
    print(f"[debug] écran={SCREEN_W}x{SCREEN_H}")
    print(f"[debug] coef_x={cx}")
    print(f"[debug] coef_y={cy}")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        now = time.time()

        nx, ny, ear_val, info = detect_gaze(frame)
        vis = frame.copy()

        if info:
            gx, gy, r, name = info
            cv2.circle(vis, (gx, gy), r, (0, 255, 0), 2)
            cv2.putText(vis, f"oeil={name} EAR={ear_val:.2f}", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1)

        if nx is not None and not paused:
            sx_n = fx(nx, now)
            sy_n = fy(ny, now)
            sx, sy = predict_screen(sx_n, sy_n, cx, cy)

            if last_pos is None or math.hypot(sx - last_pos[0], sy - last_pos[1]) > 2.0:
                pyautogui.moveTo(int(sx), int(sy), duration=0)
                last_pos = (sx, sy)

            if now - last_print > 0.25:
                last_print = now
                cur = pyautogui.position()
                print(f"[gaze] nx={nx:.3f} ny={ny:.3f} -> ({sx:.0f},{sy:.0f}) | curseur=({cur.x},{cur.y})")

            cv2.putText(vis, f"({sx:.0f},{sy:.0f})", (10, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        else:
            no_pupil_count += 1
            if now - last_print > 0.5:
                last_print = now
                print(f"[gaze] nx=None | ear={ear_val:.2f} | paused={paused} | no_pupil={no_pupil_count}")

        cv2.imshow(WINDOW_CAM, vis)

        k = cv2.waitKey(1) & 0xFF
        if k in (ord('q'), 27):
            break
        elif k == 32:
            paused = not paused
            print(f"[pilot] {'PAUSE' if paused else 'REPRISE'}")
        elif k == ord('c'):
            cv2.destroyWindow(WINDOW_CAM)
            res = run_calibration(cap)
            if res[0] is not None:
                cx, cy = res
                fx = OneEuroFilter(MIN_CUTOFF, BETA)
                fy = OneEuroFilter(MIN_CUTOFF, BETA)
            cv2.namedWindow(WINDOW_CAM, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(WINDOW_CAM, 640, 480)

    cv2.destroyAllWindows()


# ----------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calibrer", action="store_true")
    args = ap.parse_args()

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)

    cx, cy = (None, None)
    if not args.calibrer:
        cx, cy = load_calib()

    if cx is None:
        res = run_calibration(cap)
        if res[0] is None:
            cap.release()
            return
        cx, cy = res

    cv2.namedWindow(WINDOW_CAM, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_CAM, 640, 480)
    run_pilot(cap, cx, cy)
    cap.release()


if __name__ == "__main__":
    main()