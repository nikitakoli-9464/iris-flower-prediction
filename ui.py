
import os

import requests
import streamlit as st

API = os.getenv("API_URL", "http://127.0.0.1:8000")

st.title("Iris Flower Prediction")

st.write("Enter flower measurements to predict the Iris species.")

with st.form("predict"):

    sepal_length = st.number_input(
        "Sepal Length (cm)", min_value=0.0, value=5.1
    )

    sepal_width = st.number_input(
        "Sepal Width (cm)", min_value=0.0, value=3.5
    )

    petal_length = st.number_input(
        "Petal Length (cm)", min_value=0.0, value=1.4
    )

    petal_width = st.number_input(
        "Petal Width (cm)", min_value=0.0, value=0.2
    )

    submitted = st.form_submit_button("Predict")

if submitted:

    st.session_state.pop("prediction", None)

    try:
        with st.spinner("Predicting Iris species..."):

            response = requests.post(
                API + "/predict",
                json={
                    "sepal_length": sepal_length,
                    "sepal_width": sepal_width,
                    "petal_length": petal_length,
                    "petal_width": petal_width
                },
                timeout=15
            )

            response.raise_for_status()

            st.session_state["prediction"] = response.json()

    except requests.RequestException as e:
        st.error(f"Prediction unavailable. Check API connection. Error: {e}")

if "prediction" in st.session_state:

    result = st.session_state["prediction"]

    st.success("Prediction completed!")

    st.write("Predicted Iris Species:", result["prediction"])
