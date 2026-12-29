# DeepReveal — Video-Based Deepfake Classification

A beginner-friendly machine-learning project for classifying videos as **REAL** or **FAKE** using Python, OpenCV, scikit-learn, and handcrafted video-frame features.

## Features
- Extracts sampled frames from videos
- Computes simple visual features from frames
- Trains a scikit-learn classifier
- Saves the trained model
- Predicts REAL/FAKE for a new video
- Includes a small Streamlit interface

## Project structure
```
DeepReveal/
├── data/
│   ├── real/
│   └── fake/
├── models/
├── src/
│   ├── features.py
│   ├── train.py
│   └── predict.py
├── app.py
├── requirements.txt
└── README.md
```

## Dataset
Place genuine videos in `data/real/` and deepfake/manipulated videos in `data/fake/`.

This is an educational baseline, not a forensic-grade deepfake detector.

## Run
```bash
pip install -r requirements.txt
python src/train.py
python src/predict.py path/to/video.mp4
streamlit run app.py
```
