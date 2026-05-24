"""
╔══════════════════════════════════════════════════════════════════╗
║           AIR MOUSE v3 — Finger Count Gesture Controller        ║
║         Python 3.12  ·  MediaPipe 0.10+  ·  Tasks API          ║
╠══════════════════════════════════════════════════════════════════╣
║  GESTURES:                                                       ║
║  ☝️  1 finger  (index)      → Move cursor (ultra smooth)        ║
║  ✌️  2 fingers (index+mid)  → Left click  /  hold = drag        ║
║  🤟 3 fingers              → Right click (once per hold)        ║
║  🖖 4 fingers              → OPEN HAND → LEFT CLICK (once)      ║
║  🖐  5 fingers (all open)  → OPEN HAND → LEFT CLICK (once)      ║
║  ✊  0 fingers (fist)       → Pause — no action                ║
╚══════════════════════════════════════════════════════════════════╝
"""

import math, os, sys, time, urllib.request
from collections import deque
from threading import Lock

import cv2
import numpy as np
import pyautogui
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision
from mediapipe.tasks.python.vision import (
    HandLandmarker, HandLandmarkerOptions,
    HandLandmarkerResult, RunningMode,
)
from mediapipe.tasks.python.vision.hand_landmarker import HandLandmark

pyautogui.FAILSAFE = False
pyautogui.PAUSE    = 0

# ══════════════════════════════════════════════════════════════
#  CONFIG
# ══════════════════════════════════════════════════════════════

CAM_INDEX    = 0
CAM_W, CAM_H = 1280, 720
DISP_W, DISP_H = 960, 540

SMOOTH       = 0.18
MARGIN_X     = 0.10
MARGIN_Y     = 0.08
DEBOUNCE     = 5
DRAG_HOLD    = 2

CLICK_GAP    = 0.30
RCLICK_GAP   = 0.40

# Scroll (kept, but no gesture uses it now)
SCROLL_TICK  = 0.030
SCROLL_AMT   = 10

# ══════════════════════════════════════════════════════════════
#  LANDMARK SHORTCUTS
# ══════════════════════════════════════════════════════════════

FINGER_TIPS = [8,  12, 16, 20]
FINGER_PIPS = [6,  10, 14, 18]

LM_THUMB_TIP = 4
LM_THUMB_MCP = 2

EDGES = [
    (0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),
    (0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20),
    (0,2),(2,3),(3,4),
    (5,9),(9,13),(13,17),
]
TIPS_SET = {4, 8, 12, 16, 20}

# ══════════════════════════════════════════════════════════════
#  MODEL DOWNLOAD
# ══════════════════════════════════════════════════════════════

MODEL_FILE = "hand_landmarker.task"
MODEL_URL  = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)

def ensure_model() -> str:
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), MODEL_FILE)
    if os.path.exists(path):
        return path
    print("⬇️  Downloading hand model (~8 MB)...")
    def prog(n, bs, total):
        pct = min(100, int(n * bs * 100 / max(total, 1)))
        bar = "█"*(pct//4) + "░"*(25-pct//4)
        print(f"\r   [{bar}] {pct}%", end="", flush=True)
    try:
        urllib.request.urlretrieve(MODEL_URL, path, prog)
        print(f"\n✅  Model saved.\n")
    except Exception as e:
        print(f"\n❌  Download failed: {e}")
        print(f"    Manually download from:\n    {MODEL_URL}")
        print(f"    Save as: {path}")
        sys.exit(1)
    return path

# ══════════════════════════════════════════════════════════════
#  GEOMETRY
# ══════════════════════════════════════════════════════════════

def count_fingers(lm, handedness: str) -> int:
    count = 0
    for tip_i, pip_i in zip(FINGER_TIPS, FINGER_PIPS):
        if lm[tip_i].y < lm[pip_i].y:
            count += 1

    # Thumb heuristic (often the reason "open hand" becomes 4)
    if handedness == "Right":
        if lm[LM_THUMB_TIP].x < lm[LM_THUMB_MCP].x:
            count += 1
    else:
        if lm[LM_THUMB_TIP].x > lm[LM_THUMB_MCP].x:
            count += 1

    return count

def anchor_xy(lm) -> tuple[float, float]:
    return lm[8].x, lm[8].y

def to_screen(nx: float, ny: float, sw: int, sh: int) -> tuple[float, float]:
    nx = 1.0 - nx
    nx = (nx - MARGIN_X) / (1.0 - 2.0 * MARGIN_X)
    ny = (ny - MARGIN_Y) / (1.0 - 2.0 * MARGIN_Y)
    nx = max(0.0, min(1.0, nx))
    ny = max(0.0, min(1.0, ny))
    return nx * sw, ny * sh

def draw_hand(frame, lm) -> None:
    fh, fw = frame.shape[:2]
    def px(p):
        return int(p.x * fw), int(p.y * fh)

    for a, b in EDGES:
        cv2.line(frame, px(lm[a]), px(lm[b]), (55, 185, 95), 2, cv2.LINE_AA)
    for i, p in enumerate(lm):
        cx, cy = px(p)
        if i in TIPS_SET:
            cv2.circle(frame, (cx,cy), 9,  (0,240,155), -1, cv2.LINE_AA)
            cv2.circle(frame, (cx,cy), 9,  (255,255,255), 1, cv2.LINE_AA)
        else:
            cv2.circle(frame, (cx,cy), 5,  (40,150,80),  -1, cv2.LINE_AA)

# ══════════════════════════════════════════════════════════════
#  DEBOUNCER
# ══════════════════════════════════════════════════════════════

class Debouncer:
    def __init__(self, n: int):
        self.n       = n
        self.pending = -1
        self.count   = 0
        self.active  = -1

    def update(self, raw: int) -> int:
        if raw == self.pending:
            self.count = min(self.count + 1, self.n)
        else:
            self.pending = raw
            self.count   = 1
        if self.count >= self.n:
            self.active = self.pending
        return self.active

# ══════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════

def main() -> None:
    model_path = ensure_model()
    SW, SH     = pyautogui.size()
    print(f"🖥️  Screen : {SW} × {SH}")
    print(f"📷  Camera : {CAM_W} × {CAM_H}")
    print()

    lock    = Lock()
    latest: list[HandLandmarkerResult | None] = [None]

    def on_result(result, _img, _ts):
        with lock:
            latest[0] = result

    opts = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=RunningMode.LIVE_STREAM,
        num_hands=1,
        min_hand_detection_confidence=0.60,
        min_hand_presence_confidence=0.60,
        min_tracking_confidence=0.60,
        result_callback=on_result,
    )
    detector = HandLandmarker.create_from_options(opts)

    cap = cv2.VideoCapture(CAM_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  CAM_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)
    cap.set(cv2.CAP_PROP_FPS,          60)
    cap.set(cv2.CAP_PROP_BUFFERSIZE,   1)

    print("🖐️  AIR MOUSE v3 ready — press Q to quit\n")

    sx, sy       = float(SW // 2), float(SH // 2)
    left_down    = False
    two_start    = None
    last_click   = 0.0
    last_rclick  = 0.0
    last_scroll  = 0.0
    rclick_fired = False
    open_fired   = False   # used for BOTH 4 and 5 (open-hand click once)

    label      = ""
    label_col  = (255,255,255)
    label_fade = 0.0
    def lbl(t, c=(255,255,255)):
        nonlocal label, label_col, label_fade
        label, label_col, label_fade = t, c, 1.0

    deb      = Debouncer(DEBOUNCE)
    fps_buf  = deque(maxlen=30)
    prev_t   = time.time()
    frame_ms = 0

    while True:
        ret, raw_frame = cap.read()
        if not ret:
            break

        now  = time.time()
        dt   = now - prev_t
        prev_t = now
        fps_buf.append(1.0 / max(dt, 1e-9))
        frame_ms += max(1, int(dt * 1000))

        rgb = cv2.cvtColor(raw_frame, cv2.COLOR_BGR2RGB)
        detector.detect_async(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb),
            frame_ms,
        )

        disp = cv2.resize(cv2.flip(raw_frame, 1), (DISP_W, DISP_H))

        with lock:
            result = latest[0]

        lm         = None
        handedness = "Right"
        if result and result.hand_landmarks:
            lm = result.hand_landmarks[0]
            if result.handedness:
                handedness = result.handedness[0][0].category_name

        raw_count = count_fingers(lm, handedness) if lm else -1
        confirmed = deb.update(raw_count)

        if lm:
            nx, ny = anchor_xy(lm)
            tx, ty = to_screen(nx, ny, SW, SH)
            a  = min(1.0, SMOOTH * (1.0 + dt * 60))
            sx += (tx - sx) * a
            sy += (ty - sy) * a
            draw_hand(disp, lm)

        # ---------------- GESTURES ----------------

        if confirmed == -1:
            if left_down:
                pyautogui.mouseUp(button='left')
                left_down = False
            two_start    = None
            rclick_fired = False
            open_fired   = False
            if label_fade < 0.2:
                lbl("No hand", (60,60,60)); label_fade = 0.15

        elif confirmed == 0:
            if left_down:
                pyautogui.mouseUp(button='left')
                left_down = False
            two_start    = None
            rclick_fired = False
            open_fired   = False
            lbl("✊  PAUSE", (100,100,100))

        elif confirmed == 1:
            if left_down:
                pyautogui.mouseUp(button='left')
                left_down = False
            two_start    = None
            rclick_fired = False

            pyautogui.moveTo(int(sx), int(sy))
            if label_fade < 0.3:
                lbl("☝️  MOVE", (195,195,195)); label_fade = 0.25

        elif confirmed == 2:
            rclick_fired = False

            if two_start is None:
                two_start = now

            hold = now - two_start

            if not left_down:
                if hold >= DRAG_HOLD:
                    pyautogui.mouseDown(int(sx), int(sy), button='left')
                    left_down = True
                    lbl("⬛  DRAGGING", (255,65,65))
                else:
                    pyautogui.moveTo(int(sx), int(sy))
                    lbl("✌️  LEFT (hold=drag)", (255,215,75))
            else:
                pyautogui.dragTo(int(sx), int(sy), button='left', _pause=False)
                lbl("⬛  DRAGGING", (255,55,55))

        elif confirmed == 3:
            if left_down:
                pyautogui.mouseUp(button='left')
                left_down = False
            two_start = None

            if not rclick_fired:
                if now - last_rclick >= RCLICK_GAP:
                    pyautogui.rightClick(int(sx), int(sy))
                    last_rclick  = now
                    rclick_fired = True
                    lbl("🖱️  RIGHT CLICK", (255,140,55))

        elif confirmed in (4, 5):
            # OPEN HAND: many times it's detected as 4 because thumb isn't counted.
            if left_down:
                pyautogui.mouseUp(button='left')
                left_down = False
            two_start = None
            rclick_fired = False

            if not open_fired:
                if now - last_click >= CLICK_GAP:
                    pyautogui.click(int(sx), int(sy))
                    last_click = now
                    open_fired = True
                    lbl("🖐  LEFT CLICK", (100,255,140))

        # Release: 2-finger lifted → fire click if short tap
        if confirmed != 2 and two_start is not None:
            if not left_down:
                if now - last_click >= CLICK_GAP:
                    pyautogui.click(int(sx), int(sy))
                    last_click = now
                    lbl("✓  LEFT CLICK", (100,255,140))
            else:
                pyautogui.mouseUp(button='left')
                left_down = False
                lbl("✓  DRAG END", (180,255,180))
            two_start = None

        if confirmed != 3:
            rclick_fired = False
        if confirmed not in (4, 5):
            open_fired = False

        label_fade = max(0.0, label_fade - dt * 1.0)

        # ---------------- HUD ----------------
        fps = float(np.mean(fps_buf)) if fps_buf else 0

        bar = disp.copy()
        cv2.rectangle(bar, (0,0), (DISP_W,44), (8,8,8), -1)
        cv2.addWeighted(bar, 0.78, disp, 0.22, 0, disp)
        cv2.putText(disp, "AIR MOUSE v3", (12,30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.78, (55,185,95), 2, cv2.LINE_AA)
        cv2.putText(disp, f"{fps:.0f} FPS", (DISP_W-85,30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.60, (55,185,95), 1, cv2.LINE_AA)

        rc_str = str(raw_count) if raw_count >= 0 else "-"
        cc_str = str(confirmed) if confirmed >= 0 else "-"
        cv2.putText(disp, f"fingers raw={rc_str}  confirmed={cc_str}",
                    (12, DISP_H - 48),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (75,75,75), 1, cv2.LINE_AA)

        if label_fade > 0:
            col = tuple(int(c * label_fade) for c in label_col)
            cv2.putText(disp, label,
                        (DISP_W//2 - 140, DISP_H - 20),
                        cv2.FONT_HERSHEY_DUPLEX, 0.90, col, 2, cv2.LINE_AA)

        cx = int((sx / SW) * DISP_W)
        cy = int((sy / SH) * DISP_H)
        cv2.circle(disp, (cx,cy), 12, (0,240,155), 2, cv2.LINE_AA)
        cv2.circle(disp, (cx,cy),  3, (0,240,155), -1, cv2.LINE_AA)

        cv2.imshow("AIR MOUSE v3  |  Q = quit", disp)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    if left_down:
        pyautogui.mouseUp(button='left')
    detector.close()
    cap.release()
    cv2.destroyAllWindows()
    print("\n✅  Stopped.\n")


if __name__ == "__main__":
    main()