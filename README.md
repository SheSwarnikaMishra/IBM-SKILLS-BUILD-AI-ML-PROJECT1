# IBM SkillsBuild Project - Salary Prediction

This repository contains a complete end-to-end machine learning project to **predict whether an individual's income exceeds $50K** per year based on demographic and employment attributes. It was developed as part of the IBM SkillsBuild Internship Program.

The project includes:
- Data preprocessing and model training in Python (`Employee_Salary_Prediction.py`)
- A web application using Streamlit (`salary_prediction_app.py`) for interactive predictions

---

## 🧠 Problem Statement

To build a classification model that predicts an individual’s income level (<=50K or >50K) using the UCI Adult dataset (also referred locally as `"adult 3.csv"`), based on features like age, education, occupation, and weekly working hours.

---

## 📁 Project Structure

📦 IBM_SkillsBuild_Project

    ├── adult 3.csv # Input dataset 
    ├── Employee_Salary_Prediction.py # Data processing and model training script
    ├── salary_prediction_app.py # Streamlit web application
    ├── best_model.pkl # Trained model saved for inference (generated after training)
    └── README.md # Project documentation

---

## 📊 Features Used

- `age`
- `education` (encoded)
- `education-num`
- `marital-status` (encoded)
- `occupation` (encoded)
- `relationship` (encoded)
- `race` (encoded)
- `gender` (encoded)
- `capital-gain`
- `capital-loss`
- `hours-per-week`
- `native-country` (encoded)
- `workclass` (encoded)

---

## ⚙️ How to Run

### 1. 🛠️ Environment Setup

Make sure you have Python 3.7+ installed.

Install necessary libraries:

    pip install pandas numpy matplotlib seaborn scikit-learn streamlit

---


> Optionally use a virtual environment (`venv` or `conda`) for cleaner dependency management.

---

### 2. 📈 Model Training

Run the training pipeline to train models and evaluate them:

    python Employee_Salary_Prediction.pyy

---


This will:
- Clean and preprocess the dataset
- Train five ML models:
  - Logistic Regression
  - Decision Tree
  - Random Forest
  - K-Nearest Neighbors
  - Naive Bayes
- Print their accuracy and F1-scores
- Visualize model performance (if possible)

> To save the best-performing model as `best_model.pkl`, you can extend the script accordingly after evaluation.

---

### 3. 🧪 Web App Deployment with Streamlit

Once a `best_model.pkl` is available, run the web application:

    python -m streamlit run salary_prediction_app.py

---

Features:
- Users can input individual features from sliders and dropdowns
- The app instantly classifies income as `<=50K` or `>50K`
- Display of user input and prediction result

---

In browser (Streamlit app):

- Title: **Employee Salary Classifier**
- Input widgets for age, education, hours worked, etc.
- Output:

  
     <img width="1919" height="962" alt="Screenshot 2025-07-23 185603" src="https://github.com/user-attachments/assets/555c00c1-9a73-4aab-8ef2-29d5bdf0baa5" />

---

> Preprocessing uses label encoding, assuming consistent mapping in both training and app stages.

---

## 📌 Acknowledgment

This project is part of the **IBM Edunet Internship Program** under **IBM SkillsBuild**, designed for applied learning of machine learning, classification techniques, and model deployment with Python tools.

---

## 📃 License

This project is open for academic and educational purposes. Please cite credit if using in derivative works.

---
