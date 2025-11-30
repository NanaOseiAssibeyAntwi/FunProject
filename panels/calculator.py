"""
Calculator panel module
Provides a simple calculator UI and logic that the main app calls.

Panel API:
- Constructor: CalculatorPanel(x,y,w,h,title)
- contains_point((px,py)) -> bool
- render(canvas, depth_map) -> canvas with panel drawn
- on_press((rel_x,rel_y), depth_map) -> returns "pressed" or "drag" etc
- on_release()
"""

import cv2
import numpy as np
import math

class CalculatorPanel:
    def __init__(self, x=100, y=100, w=220, h=300, title="Calculator"):
        self.x, self.y, self.w, self.h = int(x), int(y), int(w), int(h)
        self.title = title
        self.dragging = False

        # Calculator state
        self.display = "0"
        self.accumulator = None
        self.pending_op = None
        self.last_input_was_op = False

        # button layout (4x4)
        self.buttons = [
            ["7","8","9","/"],
            ["4","5","6","*"],
            ["1","2","3","-"],
            ["C","0","=","+"]
        ]
        self.btn_w = (self.w - 20) // 4
        self.btn_h = 44
        self.btn_start_y = 80

    def contains_point(self, pt):
        px, py = pt
        return (self.x <= px <= self.x + self.w) and (self.y <= py <= self.y + self.h)

    def render(self, canvas, depth_map=None):
        x,y,w,h = self.x, self.y, self.w, self.h
        h_canvas, w_canvas = canvas.shape[:2]
        if x < -w or y < -h or x > w_canvas or y > h_canvas:
            return canvas

        # create panel surface
        panel = np.zeros((h, w, 3), dtype=np.uint8) + 28
        # header
        cv2.rectangle(panel, (0,0), (w, 40), (50,50,70), -1)
        cv2.putText(panel, self.title, (10, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220,220,255), 1, cv2.LINE_AA)
        # display
        cv2.rectangle(panel, (10, 50), (w-10, 80), (20,20,30), -1)
        cv2.putText(panel, self.display[-12:], (16, 73), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (120,255,120), 2)

        # draw buttons
        for r in range(4):
            for c in range(4):
                bx = 10 + c * self.btn_w
                by = self.btn_start_y + r * (self.btn_h + 8)
                label = self.buttons[r][c]
                color = (80,80,90) if label not in ("C","=") else (110,70,70) if label=="C" else (70,110,70)
                cv2.rectangle(panel, (bx,by), (bx + self.btn_w - 6, by + self.btn_h), color, -1)
                cv2.rectangle(panel, (bx,by), (bx + self.btn_w - 6, by + self.btn_h), (120,120,140), 1)
                ts = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)[0]
                tx = bx + (self.btn_w - 6 - ts[0])//2
                ty = by + (self.btn_h + ts[1])//2
                cv2.putText(panel, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220,220,220), 1)

        # put panel into canvas
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = x0 + w, y0 + h
        if y1 > canvas.shape[0] or x1 > canvas.shape[1]:
            return canvas
        roi = canvas[y0:y1, x0:x1]
        blend = cv2.addWeighted(roi, 0.25, panel, 0.75, 0)
        canvas[y0:y1, x0:x1] = blend

        # border
        cv2.rectangle(canvas, (x,y), (x+w, y+h), (100,140,220), 2)
        return canvas

    def on_press(self, rel_pt, depth_map=None):
        """rel_pt: (x,y) relative to top-left of panel in screen coords"""
        rx, ry = int(rel_pt[0]), int(rel_pt[1])
        # if click on header ==> start drag
        if 0 <= ry <= 40:
            self.dragging = True
            return "drag"
        # check buttons
        for r in range(4):
            for c in range(4):
                bx = 10 + c * self.btn_w
                by = self.btn_start_y + r * (self.btn_h + 8)
                if bx <= rx <= bx + self.btn_w - 6 and by <= ry <= by + self.btn_h:
                    label = self.buttons[r][c]
                    self._press_button(label)
                    return "pressed"
        return None

    def on_release(self):
        self.dragging = False

    # --------------- calculator logic ----------------
    def _press_button(self, label):
        if label.isdigit():
            if self.display == "0" or self.last_input_was_op:
                self.display = label
            else:
                self.display += label
            self.last_input_was_op = False
            return
        if label in "+-*/":
            # apply previous op if any
            try:
                val = float(self.display)
            except:
                val = 0.0
            if self.accumulator is None:
                self.accumulator = val
            else:
                self._apply_op(val)
            self.pending_op = label
            self.last_input_was_op = True
            return
        if label == "=":
            try:
                val = float(self.display)
            except:
                val = 0.0
            self._apply_op(val)
            self.pending_op = None
            self.last_input_was_op = True
            self.display = str(self.accumulator) if self.accumulator is not None else self.display
            # trim .0
            if self.display.endswith(".0"):
                self.display = self.display[:-2]
            return
        if label == "C":
            self.display = "0"
            self.accumulator = None
            self.pending_op = None
            self.last_input_was_op = False
            return

    def _apply_op(self, val):
        if self.pending_op is None:
            self.accumulator = val
            return
        try:
            if self.pending_op == "+":
                self.accumulator = (self.accumulator if self.accumulator is not None else 0) + val
            elif self.pending_op == "-":
                self.accumulator = (self.accumulator if self.accumulator is not None else 0) - val
            elif self.pending_op == "*":
                self.accumulator = (self.accumulator if self.accumulator is not None else 0) * val
            elif self.pending_op == "/":
                self.accumulator = (self.accumulator if self.accumulator is not None else 0) / (val if val != 0 else 1)
        except Exception:
            self.accumulator = val
        # update display
        self.display = str(self.accumulator)
        if self.display.endswith(".0"):
            self.display = self.display[:-2]
