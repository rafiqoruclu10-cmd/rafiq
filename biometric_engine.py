"""Lightweight webcam-frame analysis for the NeuroFocus AI prototype.

This is an experimental, non-medical indicator. Gaze coordinates are relative
iris positions, not calibrated screen gaze. Frames are processed in memory only.
"""
from __future__ import annotations

import time
from collections import deque
from typing import Any

import cv2
import mediapipe as mp
import numpy as np


class BiometricEngine:
    """Estimate eye openness, blink rate, relative gaze, PERCLOS and a CFI score."""

    LEFT_EYE = [362, 385, 387, 263, 373, 380]
    RIGHT_EYE = [33, 160, 158, 133, 153, 144]
    LEFT_IRIS = [474, 475, 476, 477]
    RIGHT_IRIS = [469, 470, 471, 472]

    def __init__(self, ear_threshold: float = 0.21, perclos_window_seconds: float = 60.0):
        if not 0.05 <= ear_threshold <= 0.5:
            raise ValueError("ear_threshold must be between 0.05 and 0.5")
        self.ear_threshold = ear_threshold
        self.perclos_window_seconds = max(float(perclos_window_seconds), 5.0)
        self._face_mesh = mp.solutions.face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.reset_session()

    def reset_session(self) -> None:
        self.blink_count = 0
        self.closed_frames = 0
        self.total_frames = 0
        self.start_time = time.monotonic()
        self._eye_samples: deque[tuple[float, bool]] = deque()

    @staticmethod
    def _distance(p1: tuple[float, float], p2: tuple[float, float]) -> float:
        return float(np.linalg.norm(np.asarray(p1, dtype=float) - np.asarray(p2, dtype=float)))

    @classmethod
    def _eye_aspect_ratio(cls, landmarks: Any, indices: list[int], width: int, height: int) -> float:
        points = [(landmarks[i].x * width, landmarks[i].y * height) for i in indices]
        vertical_1 = cls._distance(points[1], points[5])
        vertical_2 = cls._distance(points[2], points[4])
        horizontal = max(cls._distance(points[0], points[3]), 1e-6)
        return (vertical_1 + vertical_2) / (2.0 * horizontal)

    @staticmethod
    def _iris_ratio(landmarks: Any, iris_indices: list[int], corner_a: int,
                    corner_b: int, top_idx: int, bottom_idx: int) -> tuple[float, float]:
        iris_x = float(np.mean([landmarks[i].x for i in iris_indices]))
        iris_y = float(np.mean([landmarks[i].y for i in iris_indices]))
        # min/max avoids depending on landmark ordering or mirrored camera images.
        x1, x2 = landmarks[corner_a].x, landmarks[corner_b].x
        y1, y2 = landmarks[top_idx].y, landmarks[bottom_idx].y
        gx = np.clip((iris_x - min(x1, x2)) / max(abs(x2 - x1), 1e-6), 0.0, 1.0)
        gy = np.clip((iris_y - min(y1, y2)) / max(abs(y2 - y1), 1e-6), 0.0, 1.0)
        return float(gx), float(gy)

    def _perclos(self, now: float) -> float:
        cutoff = now - self.perclos_window_seconds
        while self._eye_samples and self._eye_samples[0][0] < cutoff:
            self._eye_samples.popleft()
        if not self._eye_samples:
            return 0.0
        return 100.0 * sum(closed for _, closed in self._eye_samples) / len(self._eye_samples)

    def analyze_frame(self, frame: np.ndarray) -> dict[str, Any]:
        if not isinstance(frame, np.ndarray) or frame.size == 0:
            raise ValueError("A non-empty OpenCV image is required")
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("Expected a 3-channel BGR image")

        height, width = frame.shape[:2]
        now = time.monotonic()
        self.total_frames += 1
        result = self._face_mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        face_detected = bool(result.multi_face_landmarks)
        gaze_x = gaze_y = 0.5
        avg_ear = None

        if face_detected:
            lm = result.multi_face_landmarks[0].landmark
            left_ear = self._eye_aspect_ratio(lm, self.LEFT_EYE, width, height)
            right_ear = self._eye_aspect_ratio(lm, self.RIGHT_EYE, width, height)
            avg_ear = (left_ear + right_ear) / 2.0
            eyes_closed = avg_ear < self.ear_threshold
            self._eye_samples.append((now, eyes_closed))
            if eyes_closed:
                self.closed_frames += 1
            elif self.closed_frames >= 2:
                self.blink_count += 1
                self.closed_frames = 0
            else:
                self.closed_frames = 0

            lgx, lgy = self._iris_ratio(lm, self.LEFT_IRIS, 362, 263, 386, 374)
            rgx, rgy = self._iris_ratio(lm, self.RIGHT_IRIS, 33, 133, 159, 145)
            gaze_x = round((lgx + rgx) / 2.0, 3)
            gaze_y = round((lgy + rgy) / 2.0, 3)

        elapsed_min = max((now - self.start_time) / 60.0, 1.0 / 60.0)
        bpm = self.blink_count / elapsed_min
        perclos = self._perclos(now)
        # Heuristic prototype score; never a clinical or diagnostic measure.
        cfi = float(np.clip(15.0 + max(bpm - 15.0, 0.0) * 1.2 + min(perclos * 1.5, 35.0), 5.0, 100.0))
        status = ("Yüksək yorğunluq göstəricisi — fasilə verin" if cfi >= 75 else
                  "Orta yorğunluq göstəricisi — qısa fasilə faydalı ola bilər" if cfi >= 45 else
                  "Aşağı yorğunluq göstəricisi")

        return {
            "face_detected": face_detected,
            "gaze_x": gaze_x,
            "gaze_y": gaze_y,
            "blink_count": self.blink_count,
            "bpm": round(float(bpm), 1),
            "perclos": round(float(perclos), 1),
            "fatigue_index": round(cfi, 1),
            "status": status,
            "ear": round(float(avg_ear), 3) if avg_ear is not None else None,
            "sample_count": len(self._eye_samples),
        }

    def close(self) -> None:
        """Release MediaPipe resources when the app session ends."""
        self._face_mesh.close()
