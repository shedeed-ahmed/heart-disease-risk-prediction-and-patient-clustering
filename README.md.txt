# Heart Disease Risk Prediction and Patient Clustering

## Project Overview

This project focuses on cardiovascular disease prediction and patient clustering using patient health data.

The goal is to build a complete machine learning workflow that includes data analysis, preprocessing, unsupervised learning, supervised machine learning, deep learning, and deployment using Streamlit.

## Dataset

The project uses the Cardiovascular Disease Dataset, which contains patient health records with features such as age, gender, height, weight, blood pressure, cholesterol, glucose, smoking, alcohol intake, physical activity, and cardiovascular disease status.

Target column:

- `cardio = 0`: No cardiovascular disease
- `cardio = 1`: Cardiovascular disease

## Project Workflow

1. Data loading and understanding
2. Exploratory Data Analysis
3. Data cleaning and preprocessing
4. Patient clustering using unsupervised learning
5. Supervised machine learning classification
6. Deep learning model using a simple DNN
7. Model comparison
8. Streamlit deployment

## Exploratory Data Analysis

The EDA section explores:

- Patient age distribution
- Blood pressure patterns
- Cholesterol and glucose levels
- Relationship between clinical features and cardiovascular disease
- Correlation between features
- Risk factor patterns

## Unsupervised Learning

Unsupervised learning was used to segment patients into different groups based on health-related features.

Models and techniques used:

- KMeans clustering
- DBSCAN
- Hierarchical clustering
- t-SNE visualization

The clustering helped identify patient groups with different risk profiles.

## Supervised Machine Learning

The supervised learning section predicts cardiovascular disease using classification models.

Models used:

- Logistic Regression
- Decision Tree
- Random Forest

The models were evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

The best traditional machine learning model was selected based on F1-score.

## Deep Learning

A simple Deep Neural Network was built to compare deep learning performance with traditional machine learning models.

The DNN used dense layers, batch normalization, dropout, and sigmoid output for binary classification.

The results showed that deep learning can be applied to structured medical data, while traditional machine learning models remain easier to interpret.

## Streamlit App

The project includes a Streamlit web application that allows users to:

- Enter patient health information
- Predict cardiovascular disease risk
- View risk probability
- Upload batch patient data
- Download prediction results
- View model information and feature importance

## Tools and Libraries

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- TensorFlow / Keras
- Streamlit
- Joblib

## How to Run the Project

1. Clone the repository:

```bash
git clone https://github.com/your-username/heart-disease-risk-prediction-and-patient-clustering.git