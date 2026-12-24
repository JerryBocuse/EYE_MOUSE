# -*- coding: utf-8 -*-
"""
Eye Mouse : déplace le curseur de la souris avec les mouvements de la pupille.
Usage : python eye_mouse.py
Touches :
  ESPACE : activer / désactiver le contrôle par l'œil
  C      : recentrer la position de référence (calibration rapide)
  Q/ESC  : quitter
"""

import os
import time
import math

import cv2
import mediapipe as mp
import numpy as np
import pyautogui
import screeninfo

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

# ----------------------------------------------------------------------
# CONFIGURATION
# ----------------------------------------------------------------------
WINDOW_CAM = "Eye Mouse - Camera"
WINDOW_DEBUG = "Eye Mouse - Debug"

# Lissage : plus petit = plus lent mais plus stable
ALPHA = 0.15

# Zone morte : si la pupille bouge de moins de X pixels par rapport à la
# dernière position, on ne déplace pas la souris (évite les tremblements)
DEAD_ZONE_PX = 2.5

# Gain : multiplicateur de déplacement (1 pixel de pupille = gain pixels souris)
GAIN_X = 8.0
GAIN_Y = 8.0

# Taille de l'écran
try:
    screen = screeninfo.get_monitors()[0]
    SCREEN_W, SCREEN_H = screen.width, screen.height
except Exception:
    SCREEN_W, SCREEN_H = 1920, 1080
print(f"[eye-mouse] Écran détecté : {SCREEN_W}x{SCREEN_H}")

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
LEFT_EYE_INDICES = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_INDICES = [362, 385, 387, 263, 373, 380]


# ----------------------------------------------------------------------
# DÉTECTION PUPILLE (repris de votre code)
# ----------------------------------------------------------------------
def get_eye_region(frame, landmarks, indices, w, h):
    points = [(int(landmarks[i].x * w), int(landmarks[i].y * h)) for i in indices]
    x_min = min(p[0] for p in points)
    x_max = max(p[0] for p in points)
    y_min = min(p[1] for p in points)
    y_max = max(p[1] for p in points)
    pad = 10
    x_min = max(0, x_min - pad)
    y_min = max(0, y_min - pad)
    x_max = min(w, x_max + pad)
    y_max = min(h, y_max + pad)
    return frame[y_min:y_max, x_min:x_max], (x_min, y_min, x_max, y_max)


def find_pupil(eye_region):
    if eye_region.size == 0:
        return None
    gray = cv2.cvtColor(eye_region, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (7, 7), 0)
    _, thresh = cv2.threshold(blurred, 60, 255, cv2.THRESH_BINARY_INV)
    kernel = np.ones((3, 3), np.uint8)
    thresh = cv2.erode(thresh, kernel, iterations=1)
    thresh = cv2.dilate(thresh, kernel, iterations=1)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < 10:
        return None
    (cx, cy), radius = cv2.minEnclosingCircle(largest)
    return int(cx), int(cy), int(radius)


def detect_pupils(frame):
    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)
    out = {"left": None, "right": None}
    if not results.multi_face_landmarks:
        return out
    landmarks = results.multi_face_landmarks[0].landmark
    for key, indices in (("left", LEFT_EYE_INDICES), ("right", RIGHT_EYE_INDICES)):
        eye, box = get_eye_region(frame, landmarks, indices, w, h)
        pupil = find_pupil(eye)
        if pupil:
            px, py, r = pupil
            gx, gy = box[0] + px, box[1] + py
            out[key] = (gx, gy, r)
    return out


def get_stable_pupil(pupils):
    return pupils["left"] if pupils["left"] else pupils["right"]


# ----------------------------------------------------------------------
# PROGRAMME PRINCIPAL
# ----------------------------------------------------------------------
def main():
    # Désactiver la sécurité pyautogui (sinon il lève une exception si on va dans un coin)
    pyautogui.FAILSAFE = False
    pyautogui.PAUSE = 0  # ne pas attendre entre les commandes

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 15)

    # Position actuelle de la souris
    mouse_x, mouse_y = pyautogui.position()

    # Référence de la pupille (centre de repos)
    ref_pupil = None
    smooth_pupil = None
    eye_active = False

    print("[eye-mouse] ESPACE = activer/désactiver | C = recentrer | Q = quitter")
    print("[eye-mouse] Placez votre visage dans le cadre, puis appuyez sur C pour fixer le centre.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        pupils = detect_pupils(frame)
        p = get_stable_pupil(pupils)

        # Dessiner la pupille sur l'image caméra
        vis = frame.copy()
        if p:
            px, py, r = p
            cv2.circle(vis, (px, py), r, (0, 255, 0), 2)
            cv2.circle(vis, (px, py), 2, (0, 0, 255), -1)

            # Lissage de la position
            if smooth_pupil is None:
                smooth_pupil = [float(px), float(py)]
            else:
                smooth_pupil[0] = ALPHA * px + (1 - ALPHA) * smooth_pupil[0]
                smooth_pupil[1] = ALPHA * py + (1 - ALPHA) * smooth_pupil[1]

            sx, sy = smooth_pupil

            # Déplacement de la souris si activé
            if eye_active:
                if ref_pupil is None:
                    ref_pupil = [sx, sy]
                dx = sx - ref_pupil[0]
                dy = sy - ref_pupil[1]

                if abs(dx) > DEAD_ZONE_PX or abs(dy) > DEAD_ZONE_PX:
                    # Déplacement relatif
                    move_x = dx * GAIN_X
                    move_y = dy * GAIN_Y
                    mouse_x = int(mouse_x + move_x)
                    mouse_y = int(mouse_y + move_y)
                    # Clamp dans l'écran
                    mouse_x = max(0, min(SCREEN_W - 1, mouse_x))
                    mouse_y = max(0, min(SCREEN_H - 1, mouse_y))
                    pyautogui.moveTo(mouse_x, mouse_y, duration=0)
                    # Réinitialiser la référence pour un contrôle relatif continu
                    ref_pupil = [sx, sy]

        # Affichage des infos sur l'image caméra
        status = "ACTIF" if eye_active else "INACTIF"
        cv2.putText(vis, f"Eye: {status} | ESPACE: toggle | C: recentrer", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0) if eye_active else (0, 0, 255), 2)
        if p:
            cv2.putText(vis, f"Pupil: ({smooth_pupil[0]:.1f}, {smooth_pupil[1]:.1f})", (10, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

        cv2.imshow(WINDOW_CAM, vis)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), 27):
            break
        elif key == 32:  # ESPACE
            eye_active = not eye_active
            if eye_active:
                # Recentrer la souris au centre de l'écran et figer la référence
                mouse_x, mouse_y = SCREEN_W // 2, SCREEN_H // 2
                pyautogui.moveTo(mouse_x, mouse_y, duration=0)
                ref_pupil = smooth_pupil.copy() if smooth_pupil else None
                print("[eye-mouse] Contrôle ACTIVÉ")
            else:
                print("[eye-mouse] Contrôle DÉSACTIVÉ")
        elif key == ord('c'):
            # Recentrer
            if smooth_pupil:
                ref_pupil = [smooth_pupil[0], smooth_pupil[1]]
                print(f"[eye-mouse] Référence recentrée à {ref_pupil}")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()