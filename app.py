import streamlit as st
import joblib
import numpy as np
import base64


def get_base64(bin_file):
    with open(bin_file, "rb") as f:
        data = f.read()
    return base64.b64encode(data).decode()
# ----------------------------
# Page Configuration
# ----------------------------
st.set_page_config(
    page_title="COVID-19 Death Prediction",
    page_icon="🦠",
    layout="wide"
)

# ----------------------------
# Load Model
# ----------------------------
model = joblib.load("covid_model.pkl")
scaler = joblib.load("scaler.pkl")

# ----------------------------
# CSS
# ----------------------------
bg_img = get_base64("covid_img.png")
st.markdown(f"""
<style>

.stApp {{
    background:
    linear-gradient(rgba(7,12,22,0.86),
                    rgba(7,12,22,0.90)),
    url("data:image/jpg;base64,{bg_img}");

    background-size: cover;
    background-position: center;
    background-repeat: no-repeat;
    background-attachment: fixed;
}}

[data-testid="stHeader"] {{
    background: rgba(0,0,0,0);
}}

[data-testid="stSidebar"] {{
    background: rgba(10,18,30,.88);
}}

.block-container {{
    background: rgba(15,23,42,.78);
    padding:2rem;
    border-radius:18px;
    backdrop-filter: blur(10px);
}}

.title{{
    text-align:center;
    color:#00E5FF;
    font-size:50px;
    font-weight:700;
}}

.subtitle{{
    text-align:center;
    color:white;
    font-size:18px;
}}

.result{{
    background:rgba(0,0,0,.55);
    border:2px solid #00E5FF;
    border-radius:18px;
    padding:25px;
}}

.big{{
    font-size:42px;
    color:#00E5FF;
    font-weight:bold;
}}

</style>
""", unsafe_allow_html=True)
# ----------------------------
# Header
# ----------------------------

st.markdown("<div class='title'>🦠 COVID-19 Death Prediction System</div>", unsafe_allow_html=True)

st.markdown("<div class='subtitle'>Predict the estimated number of COVID-19 deaths using Machine Learning</div>", unsafe_allow_html=True)

st.write("")
st.divider()

# ----------------------------
# Sidebar
# ----------------------------

st.sidebar.title("Project Details")

st.sidebar.info("""
### Model
Random Forest Regressor

### Features
- Population
- Cases
- Recovered
- Tests

### Target
Predicted Deaths
""")

# ----------------------------
# Inputs
# ----------------------------

col1, col2 = st.columns(2)

with col1:

    population = st.number_input(
        "Population",
        min_value=0,
        value=1000000,
        step=1000
    )

    cases = st.number_input(
        "Confirmed Cases",
        min_value=0,
        value=10000,
        step=100
    )

with col2:

    recovered = st.number_input(
        "Recovered Cases",
        min_value=0,
        value=5000,
        step=100
    )

    tests = st.number_input(
        "Tests Conducted",
        min_value=0,
        value=20000,
        step=100
    )

st.write("")

# ----------------------------
# Prediction
# ----------------------------

if st.button("🔍 Predict Deaths", use_container_width=True):

    test = np.array([[population, cases, recovered, tests]])

    test_scaled = scaler.transform(test)

    prediction = model.predict(test_scaled)

    st.write("")

    st.markdown(f"""
    <div class="result">
        <h2>Predicted COVID-19 Deaths</h2>
        <div class="big">{prediction[0]:,.0f}</div>
    </div>
    """, unsafe_allow_html=True)

st.write("")
st.divider()

st.caption("Developed using Streamlit • Scikit-Learn • Random Forest Regression")