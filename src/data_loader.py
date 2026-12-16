# src/data_loader.py

import os
import kagglehub
import shutil
import pandas as pd
import numpy as np

from src.config import DATA_PATH, DATASET_FILE, DATASET_NAME, DATA_URL


def file_move(file, downloaded_folder):
  source_file = os.path.join(downloaded_folder, file)
  shutil.copy(source_file, DATA_PATH)
  print(f"Copied: {file}")
  

def recursive_copy(current_path, destination):
    # Get all items in the current directory
    for item in os.listdir(current_path):
        full_item_path = os.path.join(current_path, item)

        if os.path.isdir(full_item_path):
            recursive_copy(full_item_path, destination)

        elif item.endswith(".csv") or item.endswith(".txt"):
            shutil.copy(full_item_path, destination)
            print(f"Copied: {item}")


def download_dataset():

    csv_path = os.path.join(DATA_PATH, DATASET_FILE)

    if not os.path.isfile(csv_path):
        print(f"Downloading {DATASET_NAME}...")
        downloaded_path = kagglehub.dataset_download(DATA_URL)

        os.makedirs(DATA_PATH, exist_ok=True)

        print(f"Moving files to {DATA_PATH}...")
        recursive_copy(downloaded_path, DATA_PATH)

        print("Done!")
    else:
        print(f"Dataset already exists at {csv_path}")


def read_dataset():
    
    dataset = pd.read_csv(DATA_PATH + '/' + DATASET_FILE,
                        usecols=[1,2,3],
                        dtype={"SOURCE": np.int32,
                                "TARGET": np.int32,
                                "SIGN": np.int32},
                        names=["SOURCE", "TARGET", "SIGN"],
                        header=0)
    return dataset

