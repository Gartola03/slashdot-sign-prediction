# src/preprocessing.py

from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
from sklearn.preprocessing import StandardScaler

def make_pipeline(clf, oversample=False, seed=42):
    steps = [("scaler", StandardScaler())]
    if oversample:
        steps.append(("smote", SMOTE(random_state=seed)))
    steps.append(("clf", clf))
    return Pipeline(steps)