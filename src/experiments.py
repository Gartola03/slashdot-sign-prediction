# src/experiments.py

import numpy as np

from sklearn.model_selection import cross_validate, cross_val_predict
from sklearn.metrics import roc_curve, auc


def cross_validation_execution(classifiers, X, y, cv, scoring):
  """
  Performance Measure from cross-validation to classifier.

  Parameters:
  classifiers: Classifiers list
  X: Feature set
  y: Target variable
  cv: Cross-validation object
  scoring: Performance Measure
  """
  rows = []
  all_scores = {}
  roc_data = {}

  for name, cl in classifiers.items():
    results = cross_validate(cl, X, y, cv=cv, scoring=scoring, n_jobs=-1)
    row = {
        'Classifier': name,
        'Accuracy (avg)': results['test_accuracy'].mean(),
        'Accuracy (sd)': results['test_accuracy'].std(),
        'Precision (avg)': results['test_precision'].mean(),
        'Precision (sd)': results['test_precision'].std(),
        'Recall (avg)': results['test_recall'].mean(),
        'Recall (sd)': results['test_recall'].std(),
        'MCC (avg)': results['test_mcc'].mean(),
        'MCC (sd)': results['test_mcc'].std(),
        'F1-Score (avg)': results['test_f1'].mean(),
        'F1-Score (sd)': results['test_f1'].std()
    }
    rows.append(row)
    all_scores[name] = results['test_accuracy']

    y_proba = cross_val_predict(cl, X, y, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]

    fpr, tpr, _ = roc_curve(y, y_proba)
    roc_auc = auc(fpr, tpr)

    roc_data[name] = {
        "fpr": fpr,
        "tpr": tpr,
        "auc": roc_auc
    }

  return all_scores, rows, roc_data