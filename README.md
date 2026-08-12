# 🌸 Iris Flower Classification — End-to-End Machine Learning Project

An end-to-end Machine Learning classification project that predicts the species of an Iris flower based on its sepal and petal measurements.

The project covers the complete ML workflow:

**Data Understanding → EDA → Data Preprocessing → Model Training → Model Evaluation → Model Selection → Deployment → Streamlit Application**

---

## 📌 Project Overview

The Iris Flower Classification project uses four numerical flower measurements to classify an Iris flower into one of three species:

- Iris-setosa
- Iris-versicolor
- Iris-virginica

Multiple Machine Learning classification algorithms were trained and evaluated on the same train-test split.

The best-performing model was selected based on evaluation metrics such as Accuracy, Precision, Recall, and F1-Score.

The final model is integrated into a Streamlit web application for real-time prediction.

---

## 🎯 Project Objectives

- Understand the Iris dataset
- Perform Exploratory Data Analysis (EDA)
- Prepare data for Machine Learning
- Split data into training and testing sets
- Scale numerical features
- Train multiple classification algorithms
- Compare model performance
- Select the best-performing model
- Save trained models and preprocessing objects
- Build a prediction pipeline
- Deploy the model using Streamlit

---

## 📊 Dataset

The project uses the **Iris Flower dataset**.

### Features

| Feature | Description |
|---|---|
| SepalLengthCm | Sepal length in centimeters |
| SepalWidthCm | Sepal width in centimeters |
| PetalLengthCm | Petal length in centimeters |
| PetalWidthCm | Petal width in centimeters |

### Target

`Species`

Possible classes:

```text
Iris-setosa
Iris-versicolor
Iris-virginica