
import os
import joblib
import streamlit as st

# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Zomato AI Review Analyzer",
    page_icon="🍽️",
    layout="centered"
)

# --------------------------------------------------
# 2. LOAD TRAINED MACHINE LEARNING MODEL
# --------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "zomato_rating_category_model.pkl"
)

@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            "Trained model not found. Please complete Step 6 first."
        )

    return joblib.load(MODEL_PATH)

try:
    model = load_model()
except Exception as error:
    st.error(f"Unable to load the trained model: {error}")
    st.stop()

# --------------------------------------------------
# 3. CUSTOM STYLING
# --------------------------------------------------

st.markdown("""
<style>
.main-title {
    text-align: center;
    color: #E23744;
    font-size: 38px;
    font-weight: bold;
}

.subtitle {
    text-align: center;
    color: #777777;
    font-size: 16px;
}

.result-card {
    padding: 22px;
    border-radius: 12px;
    text-align: center;
    margin-top: 15px;
}

.positive {
    background-color: #E5F7EC;
    color: #168447;
}

.negative {
    background-color: #FCE8E8;
    color: #C62828;
}

.neutral {
    background-color: #FFF4D6;
    color: #946200;
}
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# 4. APPLICATION HEADER
# --------------------------------------------------

st.markdown(
    '<div class="main-title">🍽️ Zomato AI Review Analyzer</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Analyze customer reviews using Machine Learning and NLP.'
    '</div>',
    unsafe_allow_html=True
)

st.write("")

st.success("Trained machine learning model loaded successfully!")

# --------------------------------------------------
# 5. PROJECT INFORMATION
# --------------------------------------------------

with st.expander("About this application"):
    st.write("""
    This application uses a trained TF-IDF and Logistic Regression
    pipeline to predict the rating category of a customer review.

    The model was trained using historical Zomato restaurant reviews.

    It predicts one of three categories:
    - Positive
    - Neutral
    - Negative
    """)

# --------------------------------------------------
# 6. REVIEW INPUT
# --------------------------------------------------

st.subheader("📝 Enter a Customer Review")

review = st.text_area(
    "Write your restaurant experience below:",
    placeholder=(
        "Example: The food was delicious, "
        "the staff was friendly and the service was excellent."
    ),
    height=150
)

# --------------------------------------------------
# 7. PREDICTION
# --------------------------------------------------

if st.button("🔍 Analyze Review", use_container_width=True):

    if not review.strip():
        st.warning("Please enter a review before analyzing.")

    else:
        with st.spinner("Analyzing your review..."):

            prediction = model.predict([review])[0]

            probabilities = model.predict_proba([review])[0]

            classifier = model.named_steps["classifier"]
            classes = classifier.classes_

            probability_dict = {
                category: float(probability)
                for category, probability in zip(classes, probabilities)
            }

            predicted_probability = probability_dict[prediction]

        st.divider()

        st.subheader("📊 Prediction Results")

        if prediction == "Positive":
            result_class = "positive"
            emoji = "😊"

        elif prediction == "Negative":
            result_class = "negative"
            emoji = "😞"

        else:
            result_class = "neutral"
            emoji = "😐"

        st.markdown(
            f"""
            <div class="result-card {result_class}">
                <h2>{emoji} {prediction}</h2>
                <h3>Predicted Review Category</h3>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.write("")

        st.metric(
            "Model probability for predicted category",
            f"{predicted_probability * 100:.2f}%"
        )

        st.caption(
            "These are model-estimated class probabilities, "
            "not guaranteed or calibrated confidence scores."
        )

        # ------------------------------------------
        # 8. SHOW ALL CATEGORY PROBABILITIES
        # ------------------------------------------

        st.subheader("Category Probability Breakdown")

        display_order = ["Negative", "Neutral", "Positive"]

        for category in display_order:
            probability = probability_dict.get(category, 0.0)

            st.write(f"**{category}: {probability * 100:.2f}%**")

            st.progress(probability)

        # ------------------------------------------
        # 9. SHOW ANALYZED REVIEW
        # ------------------------------------------

        with st.expander("View the review you submitted"):
            st.write(review)

# --------------------------------------------------
# 10. SIDEBAR
# --------------------------------------------------

st.sidebar.title("🍽️ Zomato AI")

st.sidebar.write("""
### Project Details

**Project:** Zomato Restaurant Analytics

**Machine Learning:** Logistic Regression

**Text Processing:** TF-IDF

**Prediction:** Rating Category

**Categories:**
- Positive
- Neutral
- Negative
""")

st.sidebar.divider()

st.sidebar.caption(
    "Developed as an academic machine learning project."
)

st.sidebar.caption(
    "Predictions are based on historical review patterns "
    "and should not be treated as verified customer ratings."
)

# --------------------------------------------------
# 11. FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Zomato AI Review Analyzer | Powered by Python, "
    "Scikit-learn and Streamlit"
)
import os

report_path = os.path.join(
    os.path.dirname(__file__),
    "reports",
    "Zomato_Analytics_Report.pdf"
)

if os.path.exists(report_path):
    with open(report_path, "rb") as pdf_file:
        st.sidebar.download_button(
            label="📄 Download PDF Report",
            data=pdf_file,
            file_name="Zomato_Analytics_Report.pdf",
            mime="application/pdf",
            use_container_width=True
        )