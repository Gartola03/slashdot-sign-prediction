# src/config.py


# ==================================
# PROJECT ROOT CONFIGURATION
# ==================================

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


# ==================================
# REPRODUCIBILITY
# ==================================

import numpy as np
import torch

SEED = 42

def set_seed(seed=SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ==================================
# DEVICE CONFIGURATION
# ==================================

TORCH_VERSION = torch.__version__
DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ==================================
# DATA CONFIGURATION
# ==================================

import os

DATASET_NAME = "slashdot"
DATASET_FILE = DATASET_NAME + ".csv"
DATA_URL = "boneacrabonjac/slashdot"
DATA_FOLDER = "data"
DATA_PATH = os.path.join(PROJECT_ROOT, DATA_FOLDER)


# ==================================
# GRAPH CONFIGURATION
# ==================================

EDGE_SIZE = 800


# ==================================
# EXPERIMENT CONFIGURATION
# ==================================

# DATASET parameters
N_SPLITS = 10

# NN parameters
HIDDEN_SIZE = 100
MAX_ITER = 500

# Models parameters
N_NEIGHBORS = 10

from sklearn.model_selection import StratifiedKFold

CV = StratifiedKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=SEED
)

from sklearn.metrics import make_scorer, matthews_corrcoef

SCORING = {
    'accuracy': 'accuracy',
    'precision': 'precision',
    'recall': 'recall',
    'mcc': make_scorer(matthews_corrcoef),
    'f1': 'f1'
}

from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn import tree
from sklearn.ensemble import RandomForestClassifier

CLASSIFIERS = {
    'Naive Bayes': GaussianNB(),
    'Neural Network': MLPClassifier(hidden_layer_sizes=(HIDDEN_SIZE,), max_iter=MAX_ITER, random_state=SEED),
    'KNeighbors': KNeighborsClassifier(n_neighbors=N_NEIGHBORS),
    'DecisionTree': tree.DecisionTreeClassifier(),
    'RandomForest': RandomForestClassifier()
}