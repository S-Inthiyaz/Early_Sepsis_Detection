import json
from services.data_loader import load_dataset
from services.preprocessing_service import prepare_training_data
from services.modeling_service import train_model
from services.visualization_service import (
    plot_training_accuracy,
    plot_training_loss,
    plot_roc_curves
)
from config import METRICS_PATH
def run_standalone_training():
    print("\n" + "="*40)
    print("STARTING SEPSIS MODEL TRAINING".center(40))
    print("="*40 + "\n")
    print("[1/5] Loading dataset...")
    df = load_dataset()
    print(f"Dataset loaded: {len(df)} records found.")
    print("[2/5] Preprocessing and preparing sequences...")

    X_seq, y_seq = prepare_training_data(df)
    
    print(f"Sequences created. X shape: {X_seq.shape}, y shape: {y_seq.shape}")
    print("[3/5] Training LSTM Model (this may take a minute)...")

    model, history, metrics = train_model(X_seq, y_seq)
    
    print("\n" + "-"*40)
    print("TRAINING SUMMARY".center(40))
    print("-"*40)
    for window, results in metrics.items():
        print(f"\nPrediction Window: {window}")
        print(f"  > Accuracy:  {results['accuracy']*100:.2f}%")
        print(f"  > Precision: {results['precision']*100:.2f}%")
        print(f"  > Recall:    {results['recall']*100:.2f}%")
        print(f"  > F1 Score:  {results['f1']*100:.2f}%")
    print("-"*40 + "\n")

    print("[4/5] Saving metrics and generating plots...")
    try:
        with open(METRICS_PATH, 'w') as f:
            json.dump(metrics, f, indent=4)
        print(f"Metrics saved to: {METRICS_PATH}")
    except Exception as e:
        print(f"Error saving metrics: {e}")
    plot_training_accuracy(history)
    plot_training_loss(history)
    predictions = model.predict(X_seq)
    plot_roc_curves(y_seq, predictions)
    print("[5/5] Training and visualization completed successfully!")
    print("\n" + "="*40 + "\n")
if __name__ == "__main__":
    run_standalone_training()
