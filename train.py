import os
import numpy as np
import librosa
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import joblib

# =================CONFIGURATION=================
DATA_ROOT = "./data"
MAX_LEN = 3  # seconds for audio loading
# ===============================================


# ================= FEATURE EXTRACTION =================
def extract_features(audio_path):
    try:
        y, sr = librosa.load(audio_path, duration=MAX_LEN)

        # MFCC features
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
        mfcc = np.mean(mfcc.T, axis=0)

        return mfcc

    except Exception as e:
        print(f"Error loading {audio_path}: {e}")
        return None


# ================= LOAD DATA =================
def load_data(root_dir, split="train"):
    X = []
    y = []

    # 0 = AI, 1 = Human
    for label, cls in enumerate(["ai", "human"]):
        class_dir = os.path.join(root_dir, cls)

        for root, _, files in os.walk(class_dir):
            normalized_root = root.replace('\\', '/')

            if f"/{split}" in normalized_root or root.endswith(split):
                for file in files:
                    if file.endswith(('.wav', '.mp3', '.flac')):
                        path = os.path.join(root, file)

                        features = extract_features(path)
                        if features is not None:
                            X.append(features)
                            y.append(label)

    print(f"{split}: Loaded {len(X)} samples")
    return np.array(X), np.array(y)


# ================= TRAIN =================
def train():
    print("Loading training data...")
    X_train, y_train = load_data(DATA_ROOT, "train")

    print("Loading validation data...")
    X_val, y_val = load_data(DATA_ROOT, "validate")

    print("Training Logistic Regression model...")
    model = LogisticRegression(max_iter=1000)

    model.fit(X_train, y_train)

    # ================= EVALUATION =================
    y_pred = model.predict(X_val)

    acc = accuracy_score(y_val, y_pred)
    print(f"\nValidation Accuracy: {acc * 100:.2f}%")

    # ================= SAVE MODEL =================
    joblib.dump(model, "logistic_model.pkl")
    print("Model saved as logistic_model.pkl")


if __name__ == "__main__":
    train()