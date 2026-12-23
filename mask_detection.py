from pathlib import Path
from threading import Lock

import cv2
import numpy as np


MASK_CLASS = 1
DETECTOR_PATH = Path(__file__).with_name("face_detection_yunet_2023mar.onnx")


def classify_masks(model, rgb_faces):
    batch = np.stack([cv2.resize(face, (128, 128)) for face in rgb_faces])
    batch = batch.astype(np.float32) / 255.0
    return np.argmax(model(batch, training=False), axis=1)


class LiveMaskDetector:
    def __init__(self):
        self.detector = cv2.FaceDetectorYN.create(
            str(DETECTOR_PATH), "", (640, 480), score_threshold=0.65
        )
        self.detector_lock = Lock()

    def annotate(self, frame, model):
        height, width = frame.shape[:2]
        with self.detector_lock:
            self.detector.setInputSize((width, height))
            _, detections = self.detector.detect(frame)

        boxes = []
        faces = []
        if detections is not None:
            for x, y, face_width, face_height, *_ in detections:
                # Include the area around the nose and chin for the mask classifier.
                pad_x, pad_y = 0.15 * face_width, 0.15 * face_height
                left = max(0, int(x - pad_x))
                top = max(0, int(y - pad_y))
                right = min(width, int(x + face_width + pad_x))
                bottom = min(height, int(y + face_height + pad_y))
                if right <= left or bottom <= top:
                    continue

                boxes.append((left, top, right, bottom))
                faces.append(cv2.cvtColor(frame[top:bottom, left:right], cv2.COLOR_BGR2RGB))

        if not faces:
            draw_label(frame, "No face detected", 8, 0, (55, 55, 55))
            return frame

        for (left, top, right, bottom), prediction in zip(boxes, classify_masks(model, faces)):
            if prediction == MASK_CLASS:
                label, color = "Mask", (62, 120, 20)
            else:
                label, color = "No mask", (40, 40, 190)

            cv2.rectangle(frame, (left, top), (right - 1, bottom - 1), color, 2)
            draw_label(frame, label, left, top, color)

        return frame


def draw_label(frame, label, left, top, color):
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.6
    padding = 5
    (text_width, text_height), baseline = cv2.getTextSize(label, font, scale, 1)
    label_width = text_width + 2 * padding
    label_height = text_height + baseline + 2 * padding
    left = max(0, min(left, frame.shape[1] - label_width))
    top = max(0, top - label_height)
    cv2.rectangle(frame, (left, top), (left + label_width, top + label_height), color, -1)
    cv2.putText(
        frame, label, (left + padding, top + padding + text_height),
        font, scale, (255, 255, 255), 1, cv2.LINE_AA,
    )
