"""Inference artifact C2. No fitted model internals are embedded here."""
import joblib
import numpy as np

THRESHOLD = 0.5
LABELS = {0:'good_credit', 1:'bad_credit'}

def load_model(model_path):
    return joblib.load(model_path)

def predict(model, X):
    positive_index = list(model.classes_).index(1)
    p = model.predict_proba(X)[:, positive_index]
    y_hat = (p >= THRESHOLD).astype(int)
    return y_hat, p
