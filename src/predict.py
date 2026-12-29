from pathlib import Path
import sys
import joblib

sys.path.append(str(Path(__file__).resolve().parent))
from features import extract_video_features

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "deepreveal_model.joblib"

if len(sys.argv) != 2:
    print("Usage: python src/predict.py <video_path>")
    raise SystemExit(1)

video_path = sys.argv[1]
model = joblib.load(MODEL_PATH)
features = extract_video_features(video_path).reshape(1, -1)

label = int(model.predict(features)[0])
proba = model.predict_proba(features)[0]

print("Prediction:", "FAKE" if label == 1 else "REAL")
print(f"REAL probability: {proba[0]:.2%}")
print(f"FAKE probability: {proba[1]:.2%}")
