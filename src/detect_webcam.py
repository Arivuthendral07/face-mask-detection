import os
import argparse
import time
import cv2
import numpy as np
import torch
import torch.nn.functional as F

from dataset import CLASS_NAMES, IMG_SIZE
from model import build_model

FACE_CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"


class MaskDetector:
    def __init__(self, model_path: str, confidence_threshold: float = 0.75,
                 alert_cooldown_sec: float = 3.0):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")

        print("[INFO] Loading trained model...")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = build_model(num_classes=len(CLASS_NAMES))
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.to(self.device)
        self.model.eval()

        self.face_detector = cv2.CascadeClassifier(FACE_CASCADE_PATH)
        self.confidence_threshold = confidence_threshold
        self.alert_cooldown_sec = alert_cooldown_sec
        self._last_alert_time = 0

    def set_confidence(self, value: float):
        self.confidence_threshold = float(value)

    def detect_faces(self, frame_gray):
        return self.face_detector.detectMultiScale(
            frame_gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
        )

    def classify_face(self, face_bgr):
        face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
        face_resized = cv2.resize(face_rgb, (IMG_SIZE, IMG_SIZE))
        face_norm = face_resized.astype("float32") / 255.0
        face_chw = np.transpose(face_norm, (2, 0, 1))
        face_tensor = torch.tensor(face_chw, dtype=torch.float32).unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits = self.model(face_tensor)
            probs = F.softmax(logits, dim=1)[0].cpu().numpy()

        label_idx = int(np.argmax(probs))
        confidence = float(probs[label_idx])
        return CLASS_NAMES[label_idx], confidence

    def maybe_alert(self, label, confidence):
        now = time.time()
        if label == "without_mask" and confidence >= self.confidence_threshold:
            if now - self._last_alert_time > self.alert_cooldown_sec:
                self._last_alert_time = now
                print(f"\a[ALERT] No mask detected! Confidence: {confidence*100:.1f}%")
                return True
        return False

    def annotate_frame(self, frame, faces_with_preds):
        for (x, y, w, h), label, confidence in faces_with_preds:
            is_masked = label == "with_mask"
            color = (0, 200, 0) if is_masked else (0, 0, 255)
            text = f"{label.replace('_', ' ').title()}: {confidence*100:.1f}%"
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(frame, text, (x, max(y - 10, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        return frame

    def process_frame(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.detect_faces(gray)

        results = []
        for (x, y, w, h) in faces:
            face_crop = frame[y:y + h, x:x + w]
            if face_crop.size == 0:
                continue
            label, confidence = self.classify_face(face_crop)
            self.maybe_alert(label, confidence)
            results.append(((x, y, w, h), label, confidence))

        return self.annotate_frame(frame, results), results


def parse_args():
    parser = argparse.ArgumentParser(description="Real-time face mask detection")
    parser.add_argument("--model", type=str, default="models/mask_detector.pt")
    parser.add_argument("--confidence", type=float, default=0.75)
    parser.add_argument("--camera", type=int, default=0)
    return parser.parse_args()


def main():
    args = parse_args()
    detector = MaskDetector(args.model, confidence_threshold=args.confidence)

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam. Check --camera index or permissions.")

    print("[INFO] Starting webcam feed. Press 'q' to quit.")
    prev_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[WARN] Failed to grab frame.")
            break

        frame, _ = detector.process_frame(frame)

        now = time.time()
        fps = 1.0 / max(now - prev_time, 1e-6)
        prev_time = now
        cv2.putText(frame, f"FPS: {fps:.1f}", (10, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

        cv2.imshow("Face Mask Detection", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()