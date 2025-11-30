import cv2
import numpy as np
import math

class CalculatorPanel:
    def __init__(self, x=100, y=100, w=340, h=460, title="Nasper Calculator"):
        self.x, self.y, self.w, self.h = x, y, w, h
        self.title = title
        self.display = "0"
        self.acc = None
        self.pending = None
        self.last_was_op = False
        self.hover_btn = None  # button currently hovered

        # Button grid
        self.btns = [
            ["7", "8", "9", "/"],
            ["4", "5", "6", "*"],
            ["1", "2", "3", "-"],
            ["C", "0", "=", "+"]
        ]

    # ---------- Position Checks ----------
    def contains_point(self, pt):
        x, y = pt
        return self.x <= x <= self.x+self.w and self.y <= y <= self.y+self.h

    def close_btn_clicked(self, pt):
        px, py = pt
        return (self.x+self.w-45 <= px <= self.x+self.w-15 and
                self.y+15 <= py <= self.y+45)

    # ---------- Rendering ----------
    def render(self, canvas, cursor_pos=None):
        panel = np.full((self.h, self.w, 3), (35, 38, 55), np.uint8)

        # Header
        cv2.rectangle(panel, (0, 0), (self.w, 55), (45, 48, 70), -1)
        cv2.putText(panel, self.title, (15, 37), cv2.FONT_HERSHEY_DUPLEX, 0.7, (255, 255, 255), 1)

        # Close button
        cv2.circle(panel, (self.w - 30, 30), 12, (235, 90, 90), -1)
        cv2.putText(panel, "x", (self.w - 35, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # Display screen (with glow)
        cv2.rectangle(panel, (15, 65), (self.w - 15, 110), (25, 25, 35), -1)
        cv2.putText(panel, self.display[-14:], (25, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (80, 255, 150), 2)

        # Buttons
        self.hover_btn = None
        for r, row in enumerate(self.btns):
            for c, b in enumerate(row):
                bx = 15 + c * 78
                by = 130 + r * 75
                rect = (bx, by, 70, 65)

                # Hover detection
                is_hover = cursor_pos and self._in_bounds(cursor_pos, (self.x+bx, self.y+by, 70, 65))
                if is_hover:
                    self.hover_btn = b

                # Button color
                base_col = (85, 95, 130)
                if b == "C": base_col = (180, 90, 90)
                elif b == "=": base_col = (70, 140, 90)
                elif b in "+-*/": base_col = (90, 110, 160)

                color = tuple(min(255, c + (40 if is_hover else 0)) for c in base_col)
                cv2.rectangle(panel, (bx, by), (bx+70, by+65), color, -1)
                cv2.putText(panel, b, (bx+23, by+45), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

        # Border glow
        overlay = panel.copy()
        cv2.rectangle(overlay, (0, 0), (self.w, self.h), (120, 200, 255), 2)
        panel = cv2.addWeighted(panel, 0.9, overlay, 0.1, 0)

        # Blend panel into canvas
        canvas[self.y:self.y+self.h, self.x:self.x+self.w] = cv2.addWeighted(
            canvas[self.y:self.y+self.h, self.x:self.x+self.w], 0.3, panel, 0.7, 0
        )
        return canvas

    # ---------- Logic ----------
    def on_press(self, rel_pt):
        x, y = rel_pt
        for r, row in enumerate(self.btns):
            for c, b in enumerate(row):
                bx = 15 + c * 78
                by = 130 + r * 75
                if bx <= x <= bx+70 and by <= y <= by+65:
                    self.press(b)

    def press(self, b):
        if b.isdigit():
            if self.display == "0" or self.last_was_op:
                self.display = b
            else:
                self.display += b
            self.last_was_op = False
        elif b in "+-*/":
            try:
                val = float(self.display)
            except:
                val = 0
            if self.acc is None:
                self.acc = val
            else:
                self.apply(val)
            self.pending = b
            self.last_was_op = True
        elif b == "=":
            try:
                val = float(self.display)
            except:
                val = 0
            self.apply(val)
            self.pending = None
            self.last_was_op = True
            if self.acc is not None:
                self.display = str(self.acc)
                if self.display.endswith(".0"):
                    self.display = self.display[:-2]
        elif b == "C":
            self.display = "0"
            self.acc = None
            self.pending = None
            self.last_was_op = False

    def apply(self, val):
        if self.pending is None:
            self.acc = val
            return
        try:
            if self.pending == "+": self.acc += val
            elif self.pending == "-": self.acc -= val
            elif self.pending == "*": self.acc *= val
            elif self.pending == "/": self.acc /= val if val != 0 else 1
        except:
            pass

    # ---------- Utility ----------
    def _in_bounds(self, pt, rect):
        x, y = pt
        rx, ry, rw, rh = rect
        return rx <= x <= rx+rw and ry <= y <= ry+rh
