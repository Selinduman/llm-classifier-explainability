"""Inference code: no fitted parameters are embedded."""
import joblib
from dataset import LABELS
THRESHOLD=0.5

def load_model(path):
    return joblib.load(path)

def predict(model,X):
    p=model.predict_proba(X)[:,list(model.classes_).index(1)]
    return (p>=THRESHOLD).astype(int),p
