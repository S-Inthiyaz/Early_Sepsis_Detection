import pandas as pd
from config import DATASET_PATH
def load_dataset():
    df = pd.read_csv(DATASET_PATH)
    return df
def preview_dataset():
    df = load_dataset()
    return df.head(10)