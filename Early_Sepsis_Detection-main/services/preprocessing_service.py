import numpy as np
import pandas as pd
import joblib
from sklearn.utils import resample
from imblearn.over_sampling import SMOTE
from sklearn.preprocessing import MinMaxScaler

from config import FEATURE_COLUMNS, TARGET_COLUMN, SEQ_LENGTH, SCALER_PATH

def prepare_features(df):

    X = df[FEATURE_COLUMNS]

    y = df[TARGET_COLUMN]

    return X, y


def create_prediction_windows(df):

    df["sepsis_6h"] = df[TARGET_COLUMN].shift(-6)

    df = df.dropna()

    return df


def scale_features(X):

    scaler = MinMaxScaler()

    X_scaled = scaler.fit_transform(X)

    joblib.dump(scaler, SCALER_PATH)

    return X_scaled, scaler


def load_scaler():

    scaler = joblib.load(SCALER_PATH)

    return scaler


def create_sequences(X, y, seq_length=SEQ_LENGTH):

    X_seq = []

    y_seq = []

    for i in range(len(X) - seq_length):

        X_seq.append(X[i:i + seq_length])

        y_seq.append(y[i + seq_length])

    return np.array(X_seq), np.array(y_seq)


def prepare_training_data(df):

    df = create_prediction_windows(df)
    X, y = prepare_features(df)
    X_scaled, scaler = scale_features(X)
    y_binary = df["sepsis_label"]
    smote = SMOTE(random_state=42)
    X_balanced, y_balanced = smote.fit_resample(X_scaled, y_binary)
    X_seq, y_seq = create_sequences(X_balanced, y_balanced)
    return X_seq, y_seq