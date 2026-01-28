import streamlit as st
import pandas as pd
import numpy as np
import pickle

try:
    model = pickle.load(open("best_model.pkl", "rb"))
except FileNotFoundError:
    st.error("Model file 'best_model.pkl' not found. Please run the model training and saving steps first.")
    st.stop()

st.title("Employee Salary Classifier")
st.write("Predict whether income is >50K or <=50K")

age = st.slider("Age", 18, 90, 30)
education_num = st.selectbox("Education Number", list(range(1, 17)))
hours = st.slider("Hours per Week", 1, 99, 40)
capital_gain = st.number_input("Capital Gain", min_value=0, value=0)
capital_loss = st.number_input("Capital Loss", min_value=0, value=0)

st.sidebar.header("Categorical Features (Encoded)")
workclass = st.sidebar.selectbox("Workclass", [0, 1, 2, 3, 4, 5, 6, 7, 8], index=2)
marital_status = st.sidebar.selectbox("Marital Status", [0, 1, 2, 3, 4, 5, 6], index=2)
occupation = st.sidebar.selectbox("Occupation", [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13], index=0)
relationship = st.sidebar.selectbox("Relationship", [0, 1, 2, 3, 4, 5], index=0)
race = st.sidebar.selectbox("Race", [0, 1, 2, 3, 4], index=4)
gender = st.sidebar.selectbox("Gender", [0, 1], index=1)
native_country = st.sidebar.selectbox("Native Country", [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40], index=38) # Example: 38 corresponds to United-States


# Predict Button
if st.button("Predict Income"):
    features = np.array([[age, workclass, education_num, marital_status,
                          occupation, relationship, race, gender,
                          capital_gain, capital_loss, hours, native_country]])

    input_data = {
        'age': age,
        'workclass': workclass,
        # 'education': education_encoded, # Need encoded education
        'educational-num': education_num,
        'marital-status': marital_status,
        'occupation': occupation,
        'relationship': relationship,
        'race': race,
        'gender': gender,
        'capital-gain': capital_gain,
        'capital-loss': capital_loss,
        'hours-per-week': hours,
        'native-country': native_country
    }

    education_encoded = st.sidebar.selectbox("Education (Encoded)", list(range(16))) # Assuming 16 unique encoded education values


    input_data = {
        'age': age,
        'workclass': workclass,
        'education': education_encoded, # Added encoded education
        'educational-num': education_num,
        'marital-status': marital_status,
        'occupation': occupation,
        'relationship': relationship,
        'race': race,
        'gender': gender,
        'capital-gain': capital_gain,
        'capital-loss': capital_loss,
        'hours-per-week': hours,
        'native-country': native_country
    }

    # Create DataFrame in the correct order
    # The order of columns in X_train was:
    # 'age', 'workclass', 'education', 'educational-num', 'marital-status', 'occupation', 'relationship', 'race', 'gender', 'capital-gain', 'capital-loss', 'hours-per-week', 'native-country'
    feature_order = ['age', 'workclass', 'education', 'educational-num', 'marital-status', 'occupation', 'relationship', 'race', 'gender', 'capital-gain', 'capital-loss', 'hours-per-week', 'native-country']

    input_df = pd.DataFrame([input_data], columns=feature_order)


    prediction = model.predict(input_df)
    result = ">50K" if prediction[0] == 1 else "<=50K"
    st.success(f"Predicted Income: {result}")

    # Optional: Display the input data
    st.sidebar.subheader("Input Data:")
    st.sidebar.write(input_df)