# Student Performance Prediction using Logistic Regression

A machine learning project that predicts whether a student will pass or fail based on their academic and lifestyle metrics. This model is built from scratch using Python, `pandas`, and `scikit-learn` to demonstrate data preprocessing, training, evaluation, and visualization of a logistic regression pipeline.

## Dataset Overview
The project uses a structured dataset (`student_data.csv`) consisting of **210 records** with pure numeric attributes:

*   **Hours_Studied**: Average hours spent studying per week.
*   **Attendance_Pct**: Percentage of classes attended (0 to 100).
*   **Sleep_Hours**: Average hours of sleep per night.
*   **Mock_Exam_Score**: Score achieved on a practice test (0 to 100).
*   **Passed (Target Variable)**: Binary classification (`1` = Pass, `0` = Fail).

## Features
*   **Data Pipeline**: Automated data loading and train-test splitting (80/20).
*   **Custom Mathematics**: Verification of model predictions by manually calculating the Logistic Sigmoid activation function (\(1 / (1 + e^{-z})\)).
*   **Data Visualization**: Matplotlib plotting showing the relationship between hours studied, predicted probabilities, and final outcomes.
