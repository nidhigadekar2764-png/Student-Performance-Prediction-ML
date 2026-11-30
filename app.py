
import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.title("Student Performance Prediction")
st.write("Predict student marks using Linear Regression")

model = joblib.load("student_performance_model.pkl")

study_hours = st.slider("Study Hours", 0, 12, 5)
attendance = st.slider("Attendance (%)", 0, 100, 85)
previous_score = st.slider("Previous Score", 0, 100, 70)
assignments = st.slider("Assignments Completed", 0, 10, 8)

if st.button("Predict Marks"):
    student = pd.DataFrame([{
        "study_hours": study_hours,
        "attendance": attendance,
        "previous_score": previous_score,
        "assignments_completed": assignments
    }])

    result = model.predict(student)[0]
    result = np.clip(result, 0, 100)

    st.success(f"Predicted Marks: {result:.2f}")

    if result >= 75:
        st.write("Performance: Good")
    elif result >= 50:
        st.write("Performance: Average")
    else:
        st.write("Performance: Needs Improvement")
