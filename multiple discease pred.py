import pickle
import streamlit as st
from streamlit_option_menu import option_menu

# loading the saved models
diabetes_model = pickle.load(open('D:/Multiple disease Prediction model/Saved model/diabetes_model.sav','rb'))
diabetes_scaler = pickle.load(open('D:/Multiple disease Prediction model/Saved model/diabetes_scaler.sav','rb'))
heart_disease_model = pickle.load(open('D:/Multiple disease Prediction model/Saved model/heart_disease_model.sav','rb'))

# sidebar for navigate
with st.sidebar:
    selected = option_menu('Multiple Disease Prediction System',
                           ['Diabetes Prediction',
                            'Heart Disease Prediction'],
                           default_index=0)

# Diabetes Prediction page
if selected == 'Diabetes Prediction':
    st.markdown("<h1 style='text-align: center;'>Diabetes Prediction Using ML</h1>",
                unsafe_allow_html=True)

    # columns for input fields
    col1, col2, col3 = st.columns(3)

    with col1:
        Pregnancies = st.text_input('Number of Pregnancies')

    with col2:
        Glucose = st.text_input('Glucose Level')

    with col3:
        BloodPressure = st.text_input('Blood Pressure value')

    with col1:
        SkinThickness = st.text_input('Skin Thickness value')

    with col2:
        Insulin = st.text_input('Insulin Level')

    with col3:
        BMI = st.text_input('BMI value')

    with col1:
        DiabetesPedigreeFunction = st.text_input('Diabetes Pedigree Function value')

    with col2:
        Age = st.text_input('Age of the Person')

    # code for prediction
    diab_diagnosis = ''

    # creating a button for Prediction
    if st.button('Diabetes Test Result'):
        user_input = [Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age]

        if '' in user_input:
            st.warning('Please fill in all 8 fields')
        else:
            user_input = [float(x) for x in user_input]
            std_input = diabetes_scaler.transform([user_input])
            diab_prediction = diabetes_model.predict(std_input)
            if (diab_prediction[0] == 1):
                diab_diagnosis = 'The person is Diabetic'
            else:
                diab_diagnosis = 'The person is Not Diabetic'

    st.success(diab_diagnosis)

# Heart Disease Prediction page
if selected == 'Heart Disease Prediction':
    st.markdown("<h1 style='text-align: center;'>Heart Disease Prediction Using ML</h1>",
                unsafe_allow_html=True)

    # columns for input fields
    col1, col2, col3 = st.columns(3)

    with col1:
        age = st.text_input('Age')

    with col2:
        sex = st.text_input('Sex')

    with col3:
        cp = st.text_input('Chest Pain ')

    with col1:
        trestbps = st.text_input('Resting Blood Pressure')

    with col2:
        chol = st.text_input('Cholesterol (mg/dl)')

    with col3:
        fbs = st.text_input('Fasting Blood Sugar ')

    with col1:
        restecg = st.text_input('Resting ECG Result ')

    with col2:
        thalach = st.text_input('Maximum Heart Rate Achieved')

    with col3:
        exang = st.text_input('Exercise Induced Angina ')

    with col1:
        oldpeak = st.text_input('ST Depression ')

    with col2:
        slope = st.text_input('Slope of Peak Exercise ST Segment ')

    with col3:
        ca = st.text_input('Major Vessels Colored by Fluoroscopy ')

    with col1:
        thal = st.text_input('Thal ')

    # code for prediction
    heart_diagnosis = ''

    # creating a button for Prediction
    if st.button('Heart Disease Test Result'):
        user_input = [age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal]

        if '' in user_input:
            st.warning('Please fill in all 13 fields')
        else:
            user_input = [float(x) for x in user_input]
            heart_prediction = heart_disease_model.predict([user_input])
            if (heart_prediction[0] == 1):
                heart_diagnosis = 'The person is having Heart Disease'
            else:
                heart_diagnosis = 'The person does not have Heart Disease'

    st.success(heart_diagnosis)