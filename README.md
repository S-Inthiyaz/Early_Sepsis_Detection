# Early Sepsis Detection Using LSTM-Based Deep Learning

## Project Overview

Early Sepsis Detection is a deep learning-based healthcare project designed to predict sepsis risk using ICU patient time-series data.

The project uses an LSTM (Long Short-Term Memory) neural network to analyze patient vital signs and identify temporal patterns associated with sepsis risk. A Flask-based web application provides patient risk assessment and monitoring.

The system categorizes patients into **Low, Medium, and High-risk groups** to support timely clinical attention.

## Objectives

- Predict sepsis risk using ICU patient time-series data.
- Analyze patient vital signs and identify temporal patterns.
- Develop an early-warning system for sepsis risk assessment.
- Provide a simple web interface for patient risk monitoring.
- Support timely medical intervention through early risk identification.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data preprocessing and manipulation |
| NumPy | Numerical computations |
| TensorFlow | Deep learning framework |
| Keras | LSTM model development |
| Flask | Web application development |

## Project Features

- Healthcare time-series data preprocessing
- LSTM-based deep learning model
- Prediction of sepsis risk
- Patient risk categorization
- Flask-based web application
- Real-time patient risk assessment and monitoring

## System Workflow

1. Collect ICU patient time-series data.
2. Preprocess the healthcare dataset using Pandas and NumPy.
3. Prepare patient data for LSTM model training.
4. Train the LSTM neural network using TensorFlow and Keras.
5. Predict sepsis risk based on patient data.
6. Categorize patients into Low, Medium, and High-risk groups.
7. Display the prediction through the Flask web application.

## Model Evaluation

The model is evaluated using the following performance metrics:

- Prediction Accuracy
- Precision
- Recall
- F1-Score
- Early Detection Rate
- False Positive Rate

These metrics help evaluate the model's prediction performance and its ability to identify patients at risk.

## Risk Classification

The application classifies patients into three risk categories:

| Risk Level | Description |
|---|---|
| Low Risk | Lower predicted sepsis risk |
| Medium Risk | Moderate predicted sepsis risk |
| High Risk | Higher predicted sepsis risk |

## Expected Outcome

The project aims to develop an early-warning system capable of identifying potential sepsis risk from patient time-series data and assisting healthcare professionals in timely medical intervention.

## Future Enhancements

- Improve model performance using additional patient data.
- Deploy the application on a cloud platform.
- Develop a patient monitoring dashboard.
- Integrate additional machine learning models for comparison.
- Improve model interpretability for healthcare applications.

## Disclaimer

This project is developed for educational and research purposes. The predictions are not intended to replace professional medical diagnosis or clinical decision-making.

## Author

**Shaik Inthiyaz**

