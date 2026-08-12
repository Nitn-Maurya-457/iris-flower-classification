# ============================
# Import libraries
# ============================
import streamlit as st
import pandas as pd
import joblib

# ===============================
# Page Configuration
# ===============================

st.set_page_config(
    page_title="Iris Flower Classification",
    page_icon="🌸",
    layout="centered"
)

# ==============================
# Custom CSS
# ==============================

st.markdown(
    """
    <style>
    
    .main {
        padding-top: 2rem;
    }
    
    .title{
        text-align: center;
        font-size: 38px;
        font-weight: 700;
        margin-bottom: 5px;
    }
    
    .subtitle {
        text=align: center;
        font-size: 16px;
        color: #666;
        margin-bottom: 30px
    }

    .prediction-box {
        padding: 25px;
        border-radius: 15px;
        text-align: center;
        border: 1px solid #e5e7eb;
        margin-top: 25px;
    }

    .prediction-title {
        font-size: 18px;
        font-weight: 600;
    }

    .prediction-result {
        font-size: 30px;
        font-weight: 700;
        margin-top: 10px;
    }

    .info-box {
        padding: 15px;
        border-radius: 10px;
        background-color: #f7f7f7;
        margin-top: 20px;
    }

    </style>
    """,
    unsafe_allow_html=True
)

# --------------------------------------------------
# Load Model and Preprocessing Objects
# --------------------------------------------------

@st.cache_resource
def load_model():

    model = joblib.load("models/naive_bayes.pkl")
    scaler = joblib.load("models/scaler.pkl")
    label_encoder = joblib.load("models/label_encoder.pkl")

    return model, scaler, label_encoder

model, scaler, label_encoder = load_model()

# --------------------------------
# Header
# --------------------------------

st.markdown(
    '<div class="title"> 🌸 Iris Flower Classification</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Machine Learning Classification using Naive Bayes'
    '</div>',
    unsafe_allow_html=True
)

# --------------------------------------------------
# Input Section
# --------------------------------------------------

st.subheader("🌱 Enter Flower Measurements")

st.write(
    "Enter the measurements of the Iris flower to predict its species."
)


col1, col2 = st.columns(2)

with col1:

    sepal_length = st.number_input(
        "Sepal Length (cm)",
        min_value=0.0,
        max_value=10.0,
        value=5.1,
        step=0.1
    )

    petal_length = st.number_input(
        "Petal Length (cm)",
        min_value=0.0,
        max_value=10.0,
        value=1.4,
        step=0.1
    )


with col2:

    sepal_width = st.number_input(
        "Sepal Width (cm)",
        min_value=0.0,
        max_value=10.0,
        value=3.5,
        step=0.1
    )

    petal_width = st.number_input(
        "Petal Width (cm)",
        min_value=0.0,
        max_value=10.0,
        value=0.2,
        step=0.1
    )


# --------------------------------------------------
# Prediction
# --------------------------------------------------

st.write("")

predict_button = st.button(
    "🔮 Predict Species",
    use_container_width=True
)


if predict_button:

    # Create input DataFrame
    input_data = pd.DataFrame(
        [[
            sepal_length,
            sepal_width,
            petal_length,
            petal_width
        ]],
        columns=[
            "SepalLengthCm",
            "SepalWidthCm",
            "PetalLengthCm",
            "PetalWidthCm"
        ]
    )

    # Apply the same scaler used during training
    input_scaled = scaler.transform(input_data)

    # Generate prediction
    prediction = model.predict(input_scaled)

    # Convert encoded label to species name
    predicted_species = label_encoder.inverse_transform(
        prediction
    )[0]

    # --------------------------------------------------
    # Prediction Result
    # --------------------------------------------------

    st.markdown(
        f"""
        <div class="prediction-box">

            <div class="prediction-title">
                🌸 Predicted Species
            </div>

            <div class="prediction-result">
                {predicted_species}
            </div>

        </div>
        """,
        unsafe_allow_html=True
    )


# --------------------------------------------------
# Model Information
# --------------------------------------------------

st.divider()

st.subheader("🤖 Model Information")

st.markdown(
    """
    <div class="info-box">

    <b>Algorithm:</b> Gaussian Naive Bayes<br>
    <b>Task:</b> Multi-class Classification<br>
    <b>Features:</b> 4 flower measurements<br>
    <b>Classes:</b> 3 Iris species

    </div>
    """,
    unsafe_allow_html=True
)


# --------------------------------------------------
# Footer
# --------------------------------------------------

st.write("")

st.caption(
    "Iris Flower Classification • Machine Learning Project"
)