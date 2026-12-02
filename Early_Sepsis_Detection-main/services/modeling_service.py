import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
from tensorflow.keras.models import load_model
from config import MODEL_PATH
from sklearn.utils.class_weight import compute_class_weight
def build_lstm_model(input_shape):
    model = Sequential()
    model.add(LSTM(128, input_shape=input_shape, return_sequences=True))
    model.add(BatchNormalization())
    model.add(Dropout(0.3))

    model.add(LSTM(64, return_sequences=False))
    model.add(BatchNormalization())
    model.add(Dropout(0.3))

    model.add(Dense(32, activation="relu"))
    model.add(Dense(1, activation="sigmoid"))
    
    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )
    return model
def train_model(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42
    )
    model = build_lstm_model((X_train.shape[1], X_train.shape[2]))
    history = model.fit(
        X_train,
        y_train,
        epochs=40,
        batch_size=32,
        validation_data=(X_test, y_test),
        verbose=1
    )
    model.save(MODEL_PATH)
    preds_prob = model.predict(X_test)
    preds = (preds_prob > 0.5).astype(int)

    acc = accuracy_score(y_test, preds)
    prec = precision_score(y_test, preds)
    rec = recall_score(y_test, preds)
    f1 = f1_score(y_test, preds)

    print("\n" + "="*40)
    print(f"MODEL ACCURACY: {acc * 100:.2f}%")
    print(f"PRECISION: {prec:.4f}")
    print(f"RECALL: {rec:.4f}")
    print(f"F1-SCORE: {f1:.4f}")
    print("="*40 + "\n")

    metrics = {
        "6h": {
            "accuracy": round(float(acc), 4),
            "precision": round(float(prec), 4),
            "recall": round(float(rec), 4),
            "f1": round(float(f1), 4)
        }
    }
    return model, history, metrics
def load_trained_model():
    model = load_model(MODEL_PATH)
    return model