import json
import os
from flask import Flask, render_template, request
from services.data_loader import load_dataset, preview_dataset
from services.preprocessing_service import prepare_training_data
from services.modeling_service import train_model
from services.visualization_service import (
    plot_training_accuracy,
    plot_training_loss,
    plot_roc_curves
)
from services.prediction_service import predict_sepsis
from config import METRICS_PATH
app = Flask(__name__)
training_metrics = None
@app.route("/")
def index():
    return render_template("index.html")
@app.route("/data")
def data_preview():

    df_preview = preview_dataset()

    table = df_preview.to_html(classes="table table-bordered")

    return render_template(
        "data_preview.html",
        table=table
    )
@app.route("/model")
def model_page():
    current_metrics = None
    if os.path.exists(METRICS_PATH):
        try:
            with open(METRICS_PATH, 'r') as f:
                current_metrics = json.load(f)
        except Exception as e:
            print(f"Error loading metrics: {e}")
    return render_template(
        "model_training.html",
        metrics=current_metrics
    )
@app.route("/train_model", methods=["POST"])
def train():
    initialize_model()
    current_metrics = None
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH, 'r') as f:
            current_metrics = json.load(f)
    return render_template(
        "model_training.html",
        metrics=current_metrics,
        training_status="Training completed successfully!"
    )
@app.route("/visualizations")
def visualizations():
    return render_template("visualizations.html")
@app.route("/prediction")
def prediction_page():
    return render_template("prediction.html")
@app.route("/predict", methods=["POST"])
def predict():
    result = predict_sepsis(request.form)
    return render_template(
        "prediction.html",
        result=result
    )
def initialize_model():
    global training_metrics
    print("\n==============================")
    print("Training Sepsis Prediction Model")
    print("==============================\n")
    df = load_dataset()
    X_seq, y_seq = prepare_training_data(df)
    model, history, metrics = train_model(X_seq, y_seq)
    training_metrics = metrics
    try:
        with open(METRICS_PATH, 'w') as f:
            json.dump(metrics, f, indent=4)
        print(f"Metrics saved to {METRICS_PATH}")
    except Exception as e:
        print(f"Error saving metrics: {e}")
    print("Generating visualization plots...")
    plot_training_accuracy(history)
    plot_training_loss(history)
    predictions = model.predict(X_seq)
    plot_roc_curves(y_seq, predictions)
    print("\nModel training completed successfully\n")
if __name__ == "__main__":
    app.run(debug=True, port=5001)