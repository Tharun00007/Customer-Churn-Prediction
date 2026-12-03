import streamlit as st
import pandas as pd
import pickle

# --------------------------------
# PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="ChurnIQ | Customer Intelligence",
    page_icon="💎",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------------
# LOAD MACHINE LEARNING MODEL
# --------------------------------

@st.cache_resource
def load_model():
    with open("churn_model.pkl", "rb") as file:
        model = pickle.load(file)

    with open("model_columns.pkl", "rb") as file:
        model_columns = pickle.load(file)

    return model, model_columns


try:
    model, model_columns = load_model()
    model_loaded = True
except Exception as e:
    model_loaded = False
    st.error(f"Model loading failed: {e}")
    st.stop()


# --------------------------------
# CUSTOM CSS DESIGN
# --------------------------------

st.markdown("""
<style>

.stApp {
    background:
        radial-gradient(circle at 10% 5%, #172554 0%, transparent 30%),
        radial-gradient(circle at 90% 10%, #312e81 0%, transparent 25%),
        #080e1d;
    color: #f8fafc;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1400px;
}

h1, h2, h3, p, label {
    color: #f8fafc;
}

.hero {
    padding: 35px;
    border-radius: 22px;
    background: linear-gradient(120deg, #172554, #312e81, #164e63);
    border: 1px solid rgba(148, 163, 184, 0.25);
    margin-bottom: 25px;
}

.hero-title {
    font-size: 38px;
    font-weight: 800;
    letter-spacing: -1px;
    color: white;
}

.hero-subtitle {
    color: #cbd5e1;
    font-size: 16px;
}

.badge {
    display: inline-block;
    padding: 7px 14px;
    border-radius: 30px;
    background: rgba(34, 211, 238, 0.15);
    color: #67e8f9;
    border: 1px solid rgba(34, 211, 238, 0.3);
    font-size: 12px;
    font-weight: bold;
}

.section-heading {
    font-size: 23px;
    font-weight: 750;
    margin-top: 20px;
    margin-bottom: 15px;
    color: #e2e8f0;
}

.info-card {
    background: linear-gradient(145deg, #17243b, #101a2d);
    border: 1px solid #293c5c;
    border-radius: 16px;
    padding: 22px;
    margin-bottom: 15px;
}

.info-label {
    color: #94a3b8;
    font-size: 13px;
    font-weight: 600;
}

.info-value {
    color: #f8fafc;
    font-size: 27px;
    font-weight: 800;
    margin-top: 7px;
}

.result-card {
    background: linear-gradient(145deg, #172554, #17243b);
    border: 1px solid #3b82f6;
    border-radius: 20px;
    padding: 28px;
    margin-top: 20px;
}

.result-title {
    font-size: 25px;
    font-weight: 800;
    color: white;
}

.result-description {
    color: #cbd5e1;
    font-size: 15px;
}

.risk-box {
    border-radius: 14px;
    padding: 18px;
    background: #111c30;
    border: 1px solid #334155;
    text-align: center;
}

.risk-number {
    font-size: 30px;
    font-weight: 800;
}

.recommendation {
    background: #14243b;
    border-left: 4px solid #38bdf8;
    border-radius: 8px;
    padding: 14px;
    margin: 10px 0;
    color: #e2e8f0;
}

div.stButton > button,
div.stFormSubmitButton > button {
    background: linear-gradient(90deg, #2563eb, #7c3aed);
    color: white;
    border: none;
    border-radius: 12px;
    height: 52px;
    font-size: 16px;
    font-weight: 750;
    width: 100%;
}

div.stButton > button:hover,
div.stFormSubmitButton > button:hover {
    border: 1px solid #67e8f9;
    color: white;
    background: linear-gradient(90deg, #1d4ed8, #6d28d9);
}

div[data-testid="stForm"] {
    background: rgba(18, 31, 52, 0.75);
    border: 1px solid #293c5c;
    border-radius: 18px;
    padding: 22px;
}

div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div {
    background-color: #111c30;
    border-color: #334155;
}

div[data-testid="stSidebar"] {
    background: #0b1425;
    border-right: 1px solid #263650;
}

hr {
    border-color: #293c5c;
}

.footer {
    text-align: center;
    color: #64748b;
    font-size: 13px;
    padding: 30px 0 10px 0;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------
# SIDEBAR
# --------------------------------

with st.sidebar:

    st.markdown("## 💎 ChurnIQ")

    st.caption("CUSTOMER INTELLIGENCE PLATFORM")

    st.markdown("---")

    page = st.radio(
        "NAVIGATION",
        ["🏠 Prediction Dashboard", "📘 About Project"]
    )

    st.markdown("---")

    st.success("● Machine Learning Model Online")

    st.caption("Model: Random Forest Classifier")

    st.caption("Version: 1.0.0")

    st.markdown("---")

    st.caption("Developed as a Machine Learning project.")


# --------------------------------
# HERO HEADER
# --------------------------------

st.markdown("""
<div class="hero">

    <span class="badge">✦ AI POWERED ANALYTICS</span>

    <div class="hero-title">
        Customer Intelligence Dashboard
    </div>

    <div class="hero-subtitle">
        Predict customer churn. Understand risk.
        Make smarter retention decisions.
    </div>

</div>
""", unsafe_allow_html=True)


# --------------------------------
# DASHBOARD PAGE
# --------------------------------

if page == "🏠 Prediction Dashboard":

    st.markdown(
        '<div class="section-heading">⚡ Customer Analysis</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Enter customer information below to generate a "
        "Machine Learning based churn prediction."
    )

    st.markdown(
        '<div class="badge">MODEL STATUS: ACTIVE</div>',
        unsafe_allow_html=True
    )

    # --------------------------------
    # CUSTOMER INPUT FORM
    # --------------------------------

    with st.form("customer_form"):

        st.markdown("### 👤 Personal Information")

        col1, col2, col3 = st.columns(3)

        with col1:
            gender = st.selectbox(
                "Gender",
                ["Male", "Female"]
            )

        with col2:
            senior = st.selectbox(
                "Senior Citizen",
                [0, 1],
                format_func=lambda x: "Yes" if x == 1 else "No"
            )

        with col3:
            partner = st.selectbox(
                "Partner",
                ["Yes", "No"]
            )

        dependents = st.selectbox(
            "Dependents",
            ["Yes", "No"]
        )

        st.markdown("---")

        st.markdown("### 📡 Service Information")

        col1, col2 = st.columns(2)

        with col1:

            phone = st.selectbox(
                "Phone Service",
                ["Yes", "No"]
            )

            multiple = st.selectbox(
                "Multiple Lines",
                ["Yes", "No", "No phone service"]
            )

            internet = st.selectbox(
                "Internet Service",
                ["DSL", "Fiber optic", "No"]
            )

            security = st.selectbox(
                "Online Security",
                ["Yes", "No", "No internet service"]
            )

            backup = st.selectbox(
                "Online Backup",
                ["Yes", "No", "No internet service"]
            )

            protection = st.selectbox(
                "Device Protection",
                ["Yes", "No", "No internet service"]
            )

        with col2:

            tech = st.selectbox(
                "Tech Support",
                ["Yes", "No", "No internet service"]
            )

            tv = st.selectbox(
                "Streaming TV",
                ["Yes", "No", "No internet service"]
            )

            movies = st.selectbox(
                "Streaming Movies",
                ["Yes", "No", "No internet service"]
            )

            contract = st.selectbox(
                "Contract Type",
                ["Month-to-month", "One year", "Two year"]
            )

            paperless = st.selectbox(
                "Paperless Billing",
                ["Yes", "No"]
            )

            payment = st.selectbox(
                "Payment Method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)"
                ]
            )

        st.markdown("---")

        st.markdown("### 💳 Billing & Customer Tenure")

        col1, col2, col3 = st.columns(3)

        with col1:
            tenure = st.slider(
                "Customer Tenure (Months)",
                0, 72, 12
            )

        with col2:
            monthly = st.number_input(
                "Monthly Charges ($)",
                min_value=0.0,
                value=70.0
            )

        with col3:
            total = st.number_input(
                "Total Charges ($)",
                min_value=0.0,
                value=840.0
            )

        st.markdown("---")

        submitted = st.form_submit_button(
            "🚀 ANALYZE CUSTOMER CHURN"
        )

    # --------------------------------
    # PREDICTION
    # --------------------------------

    if submitted:

        data = {
            "gender": gender,
            "SeniorCitizen": senior,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone,
            "MultipleLines": multiple,
            "InternetService": internet,
            "OnlineSecurity": security,
            "OnlineBackup": backup,
            "DeviceProtection": protection,
            "TechSupport": tech,
            "StreamingTV": tv,
            "StreamingMovies": movies,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment,
            "MonthlyCharges": monthly,
            "TotalCharges": total
        }

        input_df = pd.DataFrame([data])

        categories = {
            "gender": ["Female", "Male"],
            "Partner": ["No", "Yes"],
            "Dependents": ["No", "Yes"],
            "PhoneService": ["No", "Yes"],
            "MultipleLines": ["No", "No phone service", "Yes"],
            "InternetService": ["DSL", "Fiber optic", "No"],
            "OnlineSecurity": ["No", "No internet service", "Yes"],
            "OnlineBackup": ["No", "No internet service", "Yes"],
            "DeviceProtection": ["No", "No internet service", "Yes"],
            "TechSupport": ["No", "No internet service", "Yes"],
            "StreamingTV": ["No", "No internet service", "Yes"],
            "StreamingMovies": ["No", "No internet service", "Yes"],
            "Contract": ["Month-to-month", "One year", "Two year"],
            "PaperlessBilling": ["No", "Yes"],
            "PaymentMethod": [
                "Bank transfer (automatic)",
                "Credit card (automatic)",
                "Electronic check",
                "Mailed check"
            ]
        }

        for column, values in categories.items():

            input_df[column] = pd.Categorical(
                input_df[column],
                categories=values
            )

        encoded = pd.get_dummies(
            input_df,
            drop_first=True,
            dtype=int
        )

        encoded = encoded.reindex(
            columns=model_columns,
            fill_value=0
        )

        prediction = model.predict(encoded)[0]

        probabilities = model.predict_proba(encoded)[0]

        churn_index = list(model.classes_).index(1)
        stay_index = list(model.classes_).index(0)

        churn_probability = probabilities[churn_index] * 100
        stay_probability = probabilities[stay_index] * 100

        # Risk category based on model probability

        if churn_probability >= 70:
            risk = "HIGH RISK"
            risk_color = "#fb7185"

        elif churn_probability >= 40:
            risk = "MEDIUM RISK"
            risk_color = "#fbbf24"

        else:
            risk = "LOW RISK"
            risk_color = "#34d399"

        st.markdown("---")

        st.markdown(
            '<div class="section-heading">📊 Prediction Results</div>',
            unsafe_allow_html=True
        )

        # KPI CARDS

        col1, col2, col3 = st.columns(3)

        with col1:

            st.markdown(f"""
            <div class="info-card">
                <div class="info-label">CHURN PROBABILITY</div>
                <div class="info-value">{churn_probability:.1f}%</div>
            </div>
            """, unsafe_allow_html=True)

        with col2:

            st.markdown(f"""
            <div class="info-card">
                <div class="info-label">STAY PROBABILITY</div>
                <div class="info-value">{stay_probability:.1f}%</div>
            </div>
            """, unsafe_allow_html=True)

        with col3:

            st.markdown(f"""
            <div class="info-card">
                <div class="info-label">CUSTOMER RISK LEVEL</div>
                <div class="info-value" style="color:{risk_color}">
                    {risk}
                </div>
            </div>
            """, unsafe_allow_html=True)

        # PREDICTION RESULT

        if prediction == 1:

            st.markdown("""
            <div class="result-card">
                <div class="result-title">
                    ⚠️ Customer is Likely to Churn
                </div>
                <div class="result-description">
                    The Machine Learning model predicts that
                    this customer may leave the service.
                    Consider reviewing the customer's experience
                    and retention opportunities.
                </div>
            </div>
            """, unsafe_allow_html=True)

        else:

            st.markdown("""
            <div class="result-card">
                <div class="result-title">
                    ✅ Customer is Likely to Stay
                </div>
                <div class="result-description">
                    The Machine Learning model predicts that
                    this customer is more likely to continue
                    using the service.
                </div>
            </div>
            """, unsafe_allow_html=True)

        # PROBABILITY GAUGE

        st.markdown("### 🎯 Churn Risk Indicator")

        st.progress(float(churn_probability / 100))

        st.caption(
            f"Estimated churn probability: "
            f"{churn_probability:.1f}%"
        )

        # CUSTOMER INSIGHTS

        st.markdown("### 💡 Customer Insights & Recommendations")

        recommendations = []

        if contract == "Month-to-month":
            recommendations.append(
                "Offer an annual contract or loyalty benefit "
                "to encourage long-term commitment."
            )

        if tenure <= 12:
            recommendations.append(
                "Provide onboarding support and early-stage "
                "customer engagement."
            )

        if tech == "No" and internet != "No":
            recommendations.append(
                "Consider offering technical support assistance "
                "to improve the customer experience."
            )

        if security == "No" and internet != "No":
            recommendations.append(
                "Explain the benefits of online security services."
            )

        if monthly >= 80:
            recommendations.append(
                "Review the customer's pricing plan and "
                "communicate available cost-saving options."
            )

        if payment == "Electronic check":
            recommendations.append(
                "Offer convenient automatic payment options."
            )

        if not recommendations:
            recommendations.append(
                "Continue providing consistent service quality "
                "and monitor customer satisfaction."
            )

        for item in recommendations:

            st.markdown(
                f'<div class="recommendation">✦ {item}</div>',
                unsafe_allow_html=True
            )

        st.caption(
            "Note: Predictions are model estimates, not guarantees. "
            "Risk categories and recommendations are rule-based "
            "interpretations of the entered customer details."
        )


# --------------------------------
# ABOUT PROJECT PAGE
# --------------------------------

elif page == "📘 About Project":

    st.markdown("## 💎 About ChurnIQ")

    st.write(
        "ChurnIQ is a Machine Learning based customer "
        "analytics application designed to estimate "
        "customer churn probability."
    )

    st.markdown("### 🧠 Machine Learning Technology")

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("""
        <div class="info-card">
            <div class="info-label">ALGORITHM</div>
            <div class="info-value">Random Forest</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:

        st.markdown("""
        <div class="info-card">
            <div class="info-label">APPLICATION</div>
            <div class="info-value">Streamlit</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("### 🛠️ Technology Stack")

    st.write("""
    - Python
    - Pandas and NumPy
    - Scikit-learn
    - Streamlit
    - Machine Learning
    """)

    st.markdown("### 📂 Dataset")

    st.write(
        "IBM Telco Customer Churn dataset containing "
        "customer service, billing, contract and demographic "
        "information."
    )

    st.markdown("### 📈 Model Evaluation")

    st.write("""
    | Metric | Result |
    |---|---:|
    | Accuracy | 76.83% |
    | Churn Precision | 55% |
    | Churn Recall | 67% |
    | Churn F1-Score | 61% |
    """)

    st.info(
        "This is an academic Machine Learning project "
        "demonstrating customer churn prediction and "
        "interactive analytics."
    )


# --------------------------------
# FOOTER
# --------------------------------

st.markdown("""
<div class="footer">
    CHURNIQ • CUSTOMER INTELLIGENCE PLATFORM<br>
    Powered by Python, Machine Learning & Streamlit
</div>
""", unsafe_allow_html=True)