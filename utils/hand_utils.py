"""
Hand tracker utilities using MediaPipe.
Return simplified landmark info for index tip and thumb tip.
"""

import mediapipe as mp
import numpy as np
import cv2

class HandTracker:
    def __init__(self, max_hands=1, min_detect=0.5, min_track=0.5):
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            max_num_hands=max_hands,
            min_detection_confidence=min_detect,
            min_tracking_confidence=min_track
        )

    def process(self, bgr_frame):
        # returns list of dicts with 'index' and 'thumb' keys (normalized coords)
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        res = self.hands.process(rgb)
        out = []
        if res.multi_hand_landmarks:
            for lm in res.multi_hand_landmarks:
                # index tip 8, thumb tip 4
                index = lm.landmark[8]
                thumb = lm.landmark[4]
                out.append({
                    'index': (index.x, index.y),
                    'thumb': (thumb.x, thumb.y),
                    'landmarks': lm
                })
        return out

    def close(self):
        if self.hands:
            self.hands.close()
