"""
Depth worker: threaded MiDaS small inference with simple caching
Provides:
- DepthWorker.start()
- DepthWorker.submit_frame(frame)
- DepthWorker.get_depth(target_h, target_w)
- DepthWorker.stop()
"""

import threading
import time
import cv2
import numpy as np
import torch

class DepthWorker:
    def __init__(self, model_type="midas_v21_small", work_res=256, device=None):
        self.model_type = model_type
        self.work_res = work_res
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if device is None else device

        # load model lazily on start
        self.model = None
        self.transform = None

        self._frame_lock = threading.Lock()
        self._latest_frame = None
        self._latest_depth = None

        self._stop = False
        self._thread = None

    def _load_model(self):
        if self.model is not None:
            return
        print("DepthWorker loading MiDaS model:", self.model_type)
        self.model = torch.hub.load("intel-isl/MiDaS", self.model_type, trust_repo=True)
        self.model.to(self.device).eval()
        transforms = torch.hub.load("intel-isl/MiDaS", "transforms", trust_repo=True)
        if self.model_type in ("DPT_Large","DPT_Hybrid"):
            self.transform = transforms.dpt_transform
        else:
            self.transform = transforms.small_transform
        print("Depth model ready on", self.device)

    def start(self):
        self._stop = False
        self._thread = threading.Thread(target=self._worker_loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop = True
        if self._thread:
            self._thread.join(timeout=1.0)

    def submit_frame(self, frame_bgr):
        with self._frame_lock:
            self._latest_frame = frame_bgr

    def get_depth(self, target_h=None, target_w=None):
        d = self._latest_depth
        if d is None:
            return None
        if target_h is not None and target_w is not None:
            if d.shape[0] != target_h or d.shape[1] != target_w:
                return cv2.resize(d, (target_w, target_h), interpolation=cv2.INTER_CUBIC)
        return d

    def _worker_loop(self):
        self._load_model()
        while not self._stop:
            frame = None
            with self._frame_lock:
                if self._latest_frame is not None:
                    frame = self._latest_frame.copy()
                    self._latest_frame = None
            if frame is None:
                time.sleep(0.01)
                continue
            try:
                depth = self._compute_depth(frame)
                self._latest_depth = depth
            except Exception as e:
                print("DepthWorker error:", e)
                time.sleep(0.05)

    def _compute_depth(self, frame_bgr):
        # small resize keeping aspect ratio
        h,w = frame_bgr.shape[:2]
        # convert to RGB small
        small = cv2.resize(frame_bgr, (self.work_res, self.work_res))
        img_rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        input_t = self.transform(img_rgb).to(self.device)
        if input_t.dim() == 3:
            input_batch = input_t.unsqueeze(0)
        else:
            input_batch = input_t
        with torch.no_grad():
            pred = self.model(input_batch)
            if pred.dim() == 4 and pred.shape[1] == 1:
                pred = pred.squeeze(1)
            pred_resized = torch.nn.functional.interpolate(pred.unsqueeze(1), size=(small.shape[0], small.shape[1]),
                                                          mode="bicubic", align_corners=False).squeeze()
        depth_small = pred_resized.cpu().numpy()
        dmin, dmax = float(depth_small.min()), float(depth_small.max())
        if dmax - dmin > 1e-6:
            depth_small = (depth_small - dmin) / (dmax - dmin)
        else:
            depth_small = np.zeros_like(depth_small)
        depth_full = cv2.resize(depth_small.astype(np.float32), (w,h), interpolation=cv2.INTER_CUBIC)
        depth_full = np.clip(depth_full, 0.0, 1.0).astype(np.float32)
        return depth_full
