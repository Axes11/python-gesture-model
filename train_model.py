import json
import os
import numpy as np
from sklearn.ensemble import RandomForestClassifier
import joblib

DATA_DIR = "gesture_data"
OUTPUT_MODEL = "model.pkl"

X = []
y = []

print("Wczytywanie danych...")

for file in os.listdir(DATA_DIR):
    if file.endswith(".json"):
        gesture_name = file.replace(".json", "")
        with open(os.path.join(DATA_DIR, file)) as f:
            samples = json.load(f) 

        for repeat in samples:
            if isinstance(repeat[0], list):
                for frame_points in repeat:
                    if len(frame_points) == 21*3:
                        X.append(frame_points)
                        y.append(gesture_name)
                    else:
                        print(f"Pominięto ramkę o złej długości: {len(frame_points)}")
            elif len(repeat) == 21*3:
                X.append(repeat)
                y.append(gesture_name)
            else:
                print(f"Pominięto powtórzenie o złej strukturze: {repeat}")

        print(f"Załadowano gest: {gesture_name}")

X = np.array(X)
y = np.array(y)

print(f"Rozmiar danych: {X.shape}, liczba gestów: {len(np.unique(y))}")

print("Trenowanie modelu...")
model = RandomForestClassifier(n_estimators=200)
model.fit(X, y)

joblib.dump(model, OUTPUT_MODEL)
print(f"Zapisano model → {OUTPUT_MODEL}")
