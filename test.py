import os
import librosa
import numpy as np
import joblib

# ==============================
# CONFIG
# ==============================
MODEL_PATH = "logistic_model.pkl"

# 👉 CHANGE THIS PATH TO YOUR AUDIO FILE
AUDIO_PATH = r"D:\Voice_ai_x_human\file999.wav"

SAMPLING_RATE = 16000
MAX_DURATION = 3  # seconds

# Label mapping (same as training)
ID2LABEL = {0: "AI", 1: "Human"}
# ==============================


# ==============================
# CHECK FILE
# ==============================
if not os.path.exists(AUDIO_PATH):
    print("❌ File not found:", AUDIO_PATH)
    exit()


# ==============================
# LOAD MODEL
# ==============================
print("📦 Loading model...")
model = joblib.load(MODEL_PATH)


# ==============================
# FEATURE EXTRACTION
# ==============================
def extract_features(file):
    try:
        y, sr = librosa.load(file, sr=SAMPLING_RATE, duration=MAX_DURATION)

        # Ensure fixed length
        max_len = SAMPLING_RATE * MAX_DURATION
        if len(y) < max_len:
            y = np.pad(y, (0, max_len - len(y)))
        else:
            y = y[:max_len]

        # MFCC
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
        mfcc = np.mean(mfcc.T, axis=0)

        return mfcc.reshape(1, -1)

    except Exception as e:
        print("❌ Error loading audio:", e)
        return None


# ==============================
# PREDICTION
# ==============================
def predict(file):
    print("🎧 Processing audio...")

    features = extract_features(file)
    if features is None:
        return

    pred = model.predict(features)[0]
    prob = model.predict_proba(features)[0][pred]

    print("\n========== RESULT ==========")
    print(f"Prediction : {ID2LABEL[pred]}")
    print(f"Confidence : {prob * 100:.2f}%")
    print("============================")


# ==============================
# MAIN
# ==============================
if __name__ == "__main__":
    predict(AUDIO_PATH)