from pathlib import Path
import sys
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
from sklearn.model_selection import train_test_split

sys.path.append(str(Path(__file__).resolve().parent))
from features import extract_video_features

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
MODEL_DIR = Path(__file__).resolve().parents[1] / "models"
MODEL_DIR.mkdir(exist_ok=True)

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}

def collect():
    X, y, names = [], [], []

    for label, folder in [(0, "real"), (1, "fake")]:
        path = DATA_DIR / folder
        for video in sorted(path.rglob("*")):
            if video.suffix.lower() in VIDEO_EXTENSIONS:
                try:
                    print(f"Extracting: {video}")
                    X.append(extract_video_features(str(video)))
                    y.append(label)
                    names.append(str(video))
                except Exception as exc:
                    print(f"Skipped {video}: {exc}")

    if len(set(y)) < 2:
        raise RuntimeError("Add videos to both data/real and data/fake before training.")

    return np.asarray(X), np.asarray(y), names

X, y, names = collect()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced"
)
model.fit(X_train, y_train)

pred = model.predict(X_test)
print("\nAccuracy:", accuracy_score(y_test, pred))
print(classification_report(y_test, pred, target_names=["REAL", "FAKE"]))

joblib.dump(model, MODEL_DIR / "deepreveal_model.joblib")
print(f"\nModel saved to {MODEL_DIR / 'deepreveal_model.joblib'}")
