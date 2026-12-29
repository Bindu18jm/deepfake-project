import cv2
import numpy as np

def frame_features(frame):
    frame = cv2.resize(frame, (224, 224))
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Color statistics
    mean_bgr = frame.mean(axis=(0, 1))
    std_bgr = frame.std(axis=(0, 1))

    # Texture/edge statistics
    edges = cv2.Canny(gray, 100, 200)
    edge_ratio = np.mean(edges > 0)

    # Blur proxy: variance of Laplacian
    blur_score = cv2.Laplacian(gray, cv2.CV_64F).var()

    # Intensity statistics
    gray_mean = gray.mean()
    gray_std = gray.std()

    return np.array([
        *mean_bgr, *std_bgr,
        edge_ratio, blur_score,
        gray_mean, gray_std
    ], dtype=np.float32)

def extract_video_features(path, max_frames=20):
    cap = cv2.VideoCapture(path)
    features = []
    count = 0

    while count < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        features.append(frame_features(frame))
        count += 1

    cap.release()

    if not features:
        raise ValueError(f"Could not read frames from: {path}")

    return np.mean(features, axis=0)
