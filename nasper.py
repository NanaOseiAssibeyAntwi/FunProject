import cv2
import numpy as np
import mediapipe as mp
import time
import math
from calculator_panel import CalculatorPanel

# ========== CONFIG ==========
WIN_W, WIN_H = 1280, 720
CURSOR_SPEED = 2.0
CLICK_COOLDOWN = 0.4
BG_COLOR = (45, 50, 65)
ACCENT = (70, 150, 255)

# ========== HAND TRACKING ==========
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7, min_tracking_confidence=0.6)

# ========== STATES ==========
show_app_grid = False
calc_open = False
cursor_x, cursor_y = WIN_W // 2, WIN_H // 2
last_click = 0
is_clicking = False
calc_panel = CalculatorPanel(x=WIN_W // 2 - 170, y=WIN_H // 2 - 200)

# ========== HELPERS ==========
def norm_to_win(norm_x, norm_y):
    x = int(norm_x * WIN_W)
    y = int(norm_y * WIN_H)
    return x, y

def is_click_gesture(lm):
    """Detects pinch gesture between index tip and thumb tip."""
    idx_tip = lm[8]
    thumb_tip = lm[4]
    dist = math.hypot(idx_tip.x - thumb_tip.x, idx_tip.y - thumb_tip.y)
    return dist < 0.05  # smaller distance = pinch (click)

def draw_nasper_button(frame):
    """Draws the NASPER main button at screen center."""
    center = (WIN_W // 2, WIN_H // 2)
    cv2.circle(frame, center, 50, ACCENT, -1)
    cv2.putText(frame, "N", (center[0] - 15, center[1] + 15),
                cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 4)
    return center

def draw_app_grid(frame):
    """Displays app selection grid."""
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (WIN_W, WIN_H), (20, 25, 35), -1)
    cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)

    cv2.putText(frame, "Nasper Apps", (50, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (230, 230, 240), 2)
    icon_x, icon_y = WIN_W // 2 - 50, WIN_H // 2 - 50
    cv2.rectangle(frame, (icon_x, icon_y), (icon_x + 100, icon_y + 100), (90, 120, 220), -1)
    cv2.putText(frame, "Calc", (icon_x + 15, icon_y + 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    return frame, (icon_x, icon_y, 100, 100)

def in_bounds(pt, rect):
    x, y = pt
    rx, ry, rw, rh = rect
    return rx <= x <= rx + rw and ry <= y <= ry + rh

# ========== MAIN LOOP ==========
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

print("NASPER OS v3 running... Pinch (thumb + index) to click. Press Q to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    bg = np.zeros((WIN_H, WIN_W, 3), np.uint8)
    bg[:] = BG_COLOR

    # Draw NASPER central button (if no app grid or calc open)
    nasper_center = None
    if not show_app_grid and not calc_open:
        nasper_center = draw_nasper_button(bg)

    point_now = False
    if results.multi_hand_landmarks:
        lm = results.multi_hand_landmarks[0].landmark
        idx_tip = lm[8]
        x, y = norm_to_win(idx_tip.x, idx_tip.y)
        cursor_x = int(cursor_x + (x - cursor_x) * 0.2 * CURSOR_SPEED)
        cursor_y = int(cursor_y + (y - cursor_y) * 0.2 * CURSOR_SPEED)
        point_now = True
        click_now = is_click_gesture(lm)
    else:
        click_now = False

    clicked = False
    if click_now and not is_clicking and time.time() - last_click > CLICK_COOLDOWN:
        clicked = True
        last_click = time.time()
    is_clicking = click_now

    # Handle clicks
    if clicked:
        if nasper_center and math.hypot(cursor_x - nasper_center[0], cursor_y - nasper_center[1]) <= 50:
            show_app_grid = not show_app_grid
        elif show_app_grid:
            bg, calc_rect = draw_app_grid(bg)
            if in_bounds((cursor_x, cursor_y), calc_rect):
                calc_open = True
                show_app_grid = False
        elif calc_open:
            if calc_panel.contains_point((cursor_x, cursor_y)):
                calc_panel.on_press((cursor_x - calc_panel.x, cursor_y - calc_panel.y))
            elif calc_panel.close_btn_clicked((cursor_x, cursor_y)):
                calc_open = False

    # Draw interfaces
    if show_app_grid:
        bg, _ = draw_app_grid(bg)

    if calc_open:
        bg = calc_panel.render(bg)

    # Draw cursor
    cv2.circle(bg, (cursor_x, cursor_y), 8, (255, 255, 255), -1)
    if click_now:
        cv2.circle(bg, (cursor_x, cursor_y), 16, (100, 255, 150), 2)

    cv2.imshow("NASPER OS v3", bg)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
