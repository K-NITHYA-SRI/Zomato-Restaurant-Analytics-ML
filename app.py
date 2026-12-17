
import os
import joblib
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Zomato | Restaurant Intelligence Studio",
    page_icon="🍽️",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR, "models", "zomato_rating_category_model.pkl"
)

SENTIMENT_PATH = os.path.join(
    BASE_DIR, "sentiment_analysis",
    "customer_sentiment_results.csv"
)

RESTAURANT_SENTIMENT_PATH = os.path.join(
    BASE_DIR, "sentiment_analysis",
    "restaurant_wise_sentiment.csv"
)

METADATA_PATH = os.path.join(
    BASE_DIR, "data", "processed",
    "cleaned_restaurant_metadata.csv"
)

RATING_PATH = os.path.join(
    BASE_DIR, "data", "processed",
    "reviews_for_rating_analysis.csv"
)

REPORT_PATH = os.path.join(
    BASE_DIR, "reports", "Zomato_Analytics_Report.pdf"
)

# =========================================================
# 2. COLOUR PALETTE
# =========================================================

RED = "#E23744"
ORANGE = "#FF914D"
YELLOW = "#FFC857"
GREEN = "#20C997"
BLUE = "#4DA3FF"
PURPLE = "#A78BFA"
DARK = "#171923"
COLORS = [RED, ORANGE, YELLOW, GREEN, BLUE, PURPLE]

# =========================================================
# 3. CUSTOM CSS
# =========================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: linear-gradient(135deg, #10121B 0%, #191C29 55%, #202033 100%);
    color: #F7F7FA;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #191B27, #252638);
    border-right: 1px solid #34364A;
}

[data-testid="stSidebar"] * {
    color: #F7F7FA;
}

.hero {
    background: linear-gradient(120deg, #E23744, #F45B69, #FF914D);
    padding: 35px;
    border-radius: 22px;
    margin-bottom: 25px;
    box-shadow: 0 10px 35px rgba(226,55,68,0.20);
}

.hero h1 {
    color: white;
    font-size: 36px;
    font-weight: 800;
    margin: 0;
}

.hero p {
    color: #FFF1F1;
    font-size: 15px;
    margin-top: 10px;
}

.section-heading {
    font-size: 23px;
    font-weight: 750;
    color: #FFFFFF;
    margin-top: 20px;
    margin-bottom: 15px;
}

.metric-card {
    background: linear-gradient(145deg, #292D40, #222536);
    border: 1px solid #3B4057;
    padding: 21px;
    border-radius: 17px;
    min-height: 125px;
    box-shadow: 0 5px 18px rgba(0,0,0,0.13);
}

.metric-label {
    color: #B7BBCB;
    font-size: 13px;
    font-weight: 600;
}

.metric-value {
    color: white;
    font-size: 29px;
    font-weight: 800;
    margin-top: 9px;
}

.metric-caption {
    color: #A3A8B9;
    font-size: 11px;
    margin-top: 5px;
}

.info-card {
    background: #25293A;
    border: 1px solid #3A4055;
    padding: 20px;
    border-radius: 15px;
}

.result-positive {
    background: linear-gradient(120deg, #087F5B, #20C997);
    padding: 25px;
    border-radius: 18px;
    text-align: center;
}

.result-negative {
    background: linear-gradient(120deg, #A51D32, #E23744);
    padding: 25px;
    border-radius: 18px;
    text-align: center;
}

.result-neutral {
    background: linear-gradient(120deg, #946200, #E6A700);
    padding: 25px;
    border-radius: 18px;
    text-align: center;
}

.result-positive h2,
.result-negative h2,
.result-neutral h2 {
    color: white;
    font-size: 32px;
}

div.stButton > button {
    background: linear-gradient(90deg, #E23744, #FF6B73);
    color: white;
    border: none;
    border-radius: 11px;
    font-weight: 700;
    padding: 12px 20px;
    transition: 0.2s;
}

div.stButton > button:hover {
    background: linear-gradient(90deg, #C92335, #F04A5A);
    color: white;
    border: none;
    transform: translateY(-2px);
}

div[data-testid="stMetric"] {
    background: #25293A;
    border: 1px solid #3A4055;
    padding: 15px;
    border-radius: 13px;
}

h1, h2, h3 {
    color: #FFFFFF;
}

p, label {
    color: #D1D4DF;
}

[data-testid="stDataFrame"] {
    border-radius: 12px;
}

.footer {
    text-align: center;
    color: #9297A9;
    font-size: 12px;
    padding: 25px;
}

</style>
""", unsafe_allow_html=True)

# =========================================================
# 4. LOAD DATA
# =========================================================

@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        return None
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_csv(path):
    if os.path.exists(path):
        return pd.read_csv(path)
    return pd.DataFrame()


model = load_model()

sentiment_df = load_csv(SENTIMENT_PATH)
restaurant_sentiment_df = load_csv(RESTAURANT_SENTIMENT_PATH)
metadata_df = load_csv(METADATA_PATH)
rating_df = load_csv(RATING_PATH)

# Normalize sentiment labels and dates where available

if not sentiment_df.empty:
    if "Review_Date" in sentiment_df.columns:
        sentiment_df["Review_Date"] = pd.to_datetime(
            sentiment_df["Review_Date"], errors="coerce"
        )

if not rating_df.empty:
    if "Review_Date" in rating_df.columns:
        rating_df["Review_Date"] = pd.to_datetime(
            rating_df["Review_Date"], errors="coerce"
        )

# =========================================================
# 5. HELPER FUNCTIONS
# =========================================================

def metric_card(label, value, caption, icon):
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">{icon} {label}</div>
        <div class="metric-value">{value}</div>
        <div class="metric-caption">{caption}</div>
    </div>
    """, unsafe_allow_html=True)


def section(title):
    st.markdown(
        f'<div class="section-heading">{title}</div>',
        unsafe_allow_html=True
    )


def chart_layout(fig, height=380):
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#E8EAF2", family="Inter"),
        margin=dict(l=15, r=15, t=45, b=15),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            font=dict(color="#E8EAF2")
        )
    )
    fig.update_xaxes(
        gridcolor="#36394B",
        zerolinecolor="#36394B"
    )
    fig.update_yaxes(
        gridcolor="#36394B",
        zerolinecolor="#36394B"
    )
    return fig


def has_columns(df, columns):
    return not df.empty and all(
        col in df.columns for col in columns
    )


def format_percent(value):
    return f"{value:.2f}%"


# =========================================================
# 6. SIDEBAR NAVIGATION
# =========================================================

st.sidebar.markdown("""
<div style="text-align:center; padding:15px 0 25px 0;">
    <div style="font-size:45px;">🍽️</div>
    <h2 style="color:#E23744; margin:0;">ZOMATO AI</h2>
    <p style="color:#AEB2C3; font-size:12px;">
        RESTAURANT INTELLIGENCE
    </p>
</div>
""", unsafe_allow_html=True)

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "🏠 Overview",
        "🍴 Restaurant Explorer",
        "💬 Customer Sentiment",
        "⭐ Rating Insights",
        "🤖 AI Review Predictor",
        "📄 Reports & About"
    ]
)

st.sidebar.divider()

st.sidebar.markdown("### 📌 Project Information")
st.sidebar.write("**Model:** Logistic Regression")
st.sidebar.write("**Text Features:** TF-IDF")
st.sidebar.write("**Sentiment:** VADER")
st.sidebar.write("**Interface:** Streamlit")

if os.path.exists(REPORT_PATH):
    with open(REPORT_PATH, "rb") as pdf:
        st.sidebar.download_button(
            "📥 Download PDF Report",
            data=pdf.read(),
            file_name="Zomato_Analytics_Report.pdf",
            mime="application/pdf",
            use_container_width=True
        )

st.sidebar.divider()
st.sidebar.caption("Academic Machine Learning Project")
st.sidebar.caption("Historical dataset: 2016–2019")

# =========================================================
# 7. COMMON HEADER
# =========================================================

st.markdown("""
<div class="hero">
    <h1>🍽️ Zomato Restaurant Intelligence Studio</h1>
    <p>
        Explore restaurant analytics, understand customer experiences
        and discover insights using Machine Learning and NLP.
    </p>
</div>
""", unsafe_allow_html=True)

# =========================================================
# 8. OVERVIEW PAGE
# =========================================================

if page == "🏠 Overview":

    section("📊 Project Overview")

    total_reviews = (
        len(sentiment_df)
        if not sentiment_df.empty else 9955
    )

    total_restaurants = (
        sentiment_df["Restaurant"].nunique()
        if "Restaurant" in sentiment_df.columns
        else 100
    )

    positive_count = 0
    negative_count = 0
    neutral_count = 0

    if "Sentiment" in sentiment_df.columns:
        counts = sentiment_df["Sentiment"].value_counts()
        positive_count = int(counts.get("Positive", 0))
        negative_count = int(counts.get("Negative", 0))
        neutral_count = int(counts.get("Neutral", 0))

    positive_pct = (
        positive_count / total_reviews * 100
        if total_reviews else 0
    )

    average_rating = (
        pd.to_numeric(rating_df["Rating"], errors="coerce").mean()
        if "Rating" in rating_df.columns else 0
    )

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        metric_card(
            "Customer Reviews",
            f"{total_reviews:,}",
            "Usable historical reviews",
            "💬"
        )

    with c2:
        metric_card(
            "Restaurants",
            f"{total_restaurants:,}",
            "Represented in review dataset",
            "🍴"
        )

    with c3:
        metric_card(
            "Positive Sentiment",
            format_percent(positive_pct),
            "VADER classification",
            "😊"
        )

    with c4:
        metric_card(
            "Average Rating",
            f"{average_rating:.2f}/5" if pd.notna(average_rating)
            else "N/A",
            "Historical customer ratings",
            "⭐"
        )

    section("📈 Customer Experience at a Glance")

    col1, col2 = st.columns(2)

    with col1:
        if "Sentiment" in sentiment_df.columns:
            sentiment_counts = (
                sentiment_df["Sentiment"]
                .value_counts()
                .reindex(
                    ["Positive", "Neutral", "Negative"],
                    fill_value=0
                )
                .reset_index()
            )
            sentiment_counts.columns = ["Sentiment", "Reviews"]

            fig = px.pie(
                sentiment_counts,
                names="Sentiment",
                values="Reviews",
                hole=0.62,
                color="Sentiment",
                color_discrete_map={
                    "Positive": GREEN,
                    "Neutral": YELLOW,
                    "Negative": RED
                },
                title="Customer Sentiment Distribution"
            )
            fig.update_traces(
                textposition="inside",
                textinfo="percent+label"
            )
            st.plotly_chart(
                chart_layout(fig),
                use_container_width=True
            )
        else:
            st.info("Sentiment data is not available.")

    with col2:
        if "Rating" in rating_df.columns:
            rating_plot = rating_df.copy()
            rating_plot["Rating"] = pd.to_numeric(
                rating_plot["Rating"], errors="coerce"
            )
            rating_plot = rating_plot.dropna(subset=["Rating"])

            fig = px.histogram(
                rating_plot,
                x="Rating",
                nbins=10,
                color_discrete_sequence=[ORANGE],
                title="Customer Rating Distribution"
            )
            st.plotly_chart(
                chart_layout(fig),
                use_container_width=True
            )
        else:
            st.info("Rating data is not available.")

    section("📅 Historical Review Activity")

    if has_columns(sentiment_df, ["Review_Date"]):
        monthly = (
            sentiment_df.dropna(subset=["Review_Date"])
            .assign(
                Month=lambda x: x["Review_Date"].dt.to_period("M").astype(str)
            )
            .groupby("Month")
            .size()
            .reset_index(name="Reviews")
        )

        fig = px.area(
            monthly,
            x="Month",
            y="Reviews",
            title="Monthly Customer Review Activity",
            color_discrete_sequence=[RED]
        )
        st.plotly_chart(
            chart_layout(fig, 340),
            use_container_width=True
        )
    else:
        st.info("Historical date information is unavailable.")

    st.caption(
        "All insights are based on the supplied historical dataset, "
        "not current restaurant performance."
    )

# =========================================================
# 9. RESTAURANT EXPLORER
# =========================================================

elif page == "🍴 Restaurant Explorer":

    section("🍴 Restaurant Explorer")

    if "Restaurant" not in sentiment_df.columns:
        st.warning("Restaurant-level sentiment data is unavailable.")
    else:
        restaurants = sorted(
            sentiment_df["Restaurant"].dropna().unique().tolist()
        )

        selected = st.selectbox(
            "Choose a restaurant",
            restaurants
        )

        selected_df = sentiment_df[
            sentiment_df["Restaurant"] == selected
        ].copy()

        avg_sentiment = (
            pd.to_numeric(
                selected_df["compound"], errors="coerce"
            ).mean()
            if "compound" in selected_df.columns else 0
        )

        avg_rating = (
            pd.to_numeric(
                selected_df["Rating"], errors="coerce"
            ).mean()
            if "Rating" in selected_df.columns else 0
        )

        count = len(selected_df)

        a, b, c = st.columns(3)

        with a:
            metric_card(
                "Reviews",
                f"{count:,}",
                "Available customer reviews",
                "💬"
            )

        with b:
            metric_card(
                "Average Rating",
                f"{avg_rating:.2f}/5"
                if pd.notna(avg_rating) else "N/A",
                "Historical rating",
                "⭐"
            )

        with c:
            metric_card(
                "Average Sentiment",
                f"{avg_sentiment:.3f}"
                if pd.notna(avg_sentiment) else "N/A",
                "VADER compound score",
                "💚"
            )

        section("Sentiment Breakdown")

        if "Sentiment" in selected_df.columns:
            breakdown = (
                selected_df["Sentiment"]
                .value_counts()
                .reindex(
                    ["Positive", "Neutral", "Negative"],
                    fill_value=0
                )
                .reset_index()
            )
            breakdown.columns = ["Sentiment", "Reviews"]

            fig = px.bar(
                breakdown,
                x="Sentiment",
                y="Reviews",
                color="Sentiment",
                color_discrete_map={
                    "Positive": GREEN,
                    "Neutral": YELLOW,
                    "Negative": RED
                },
                title="Review Sentiment Breakdown"
            )
            st.plotly_chart(
                chart_layout(fig, 320),
                use_container_width=True
            )

        section("Restaurant Information")

        if (
            not metadata_df.empty
            and "Name" in metadata_df.columns
        ):
            info = metadata_df[
                metadata_df["Name"].astype(str).str.strip()
                == str(selected).strip()
            ]

            if not info.empty:
                display_columns = [
                    c for c in
                    ["Name", "Cuisines", "Cost", "Collections", "Timings"]
                    if c in info.columns
                ]
                st.dataframe(
                    info[display_columns],
                    use_container_width=True,
                    hide_index=True
                )

        section("Customer Reviews")

        display_columns = [
            c for c in
            ["Review_Date", "Rating", "Sentiment", "Review"]
            if c in selected_df.columns
        ]

        if display_columns:
            st.dataframe(
                selected_df[display_columns].head(100),
                use_container_width=True,
                hide_index=True
            )
        else:
            st.info("Review details are unavailable.")

        csv_data = selected_df.to_csv(index=False).encode("utf-8")

        st.download_button(
            "📥 Download Restaurant Reviews",
            data=csv_data,
            file_name="restaurant_reviews.csv",
            mime="text/csv"
        )

# =========================================================
# 10. CUSTOMER SENTIMENT
# =========================================================

elif page == "💬 Customer Sentiment":

    section("💬 Customer Sentiment Intelligence")

    if sentiment_df.empty or "Sentiment" not in sentiment_df.columns:
        st.warning("Sentiment analysis results could not be loaded.")
    else:
        counts = sentiment_df["Sentiment"].value_counts()

        total = len(sentiment_df)

        positive = int(counts.get("Positive", 0))
        neutral = int(counts.get("Neutral", 0))
        negative = int(counts.get("Negative", 0))

        a, b, c = st.columns(3)

        with a:
            metric_card(
                "Positive Reviews",
                f"{positive:,}",
                f"{positive/total*100:.2f}% of reviews",
                "😊"
            )

        with b:
            metric_card(
                "Neutral Reviews",
                f"{neutral:,}",
                f"{neutral/total*100:.2f}% of reviews",
                "😐"
            )

        with c:
            metric_card(
                "Negative Reviews",
                f"{negative:,}",
                f"{negative/total*100:.2f}% of reviews",
                "😞"
            )

        col1, col2 = st.columns(2)

        with col1:
            data = pd.DataFrame({
                "Sentiment": ["Positive", "Neutral", "Negative"],
                "Reviews": [positive, neutral, negative]
            })

            fig = px.pie(
                data,
                names="Sentiment",
                values="Reviews",
                hole=0.6,
                color="Sentiment",
                color_discrete_map={
                    "Positive": GREEN,
                    "Neutral": YELLOW,
                    "Negative": RED
                },
                title="Sentiment Share"
            )
            st.plotly_chart(
                chart_layout(fig),
                use_container_width=True
            )

        with col2:
            if "compound" in sentiment_df.columns:
                fig = px.histogram(
                    sentiment_df,
                    x="compound",
                    nbins=35,
                    color_discrete_sequence=[PURPLE],
                    title="VADER Compound Score Distribution"
                )
                st.plotly_chart(
                    chart_layout(fig),
                    use_container_width=True
                )
            else:
                st.info("Compound scores are unavailable.")

        section("Restaurant-wise Sentiment")

        if (
            not restaurant_sentiment_df.empty
            and "Restaurant" in restaurant_sentiment_df.columns
        ):
            sort_column = (
                "Average_Sentiment"
                if "Average_Sentiment" in restaurant_sentiment_df.columns
                else None
            )

            if sort_column:
                top = restaurant_sentiment_df.sort_values(
                    sort_column, ascending=False
                ).head(10)

                fig = px.bar(
                    top,
                    x=sort_column,
                    y="Restaurant",
                    orientation="h",
                    color=sort_column,
                    color_continuous_scale="RdYlGn",
                    title="Top 10 Restaurants by Average Sentiment"
                )
                fig.update_layout(
                    yaxis=dict(autorange="reversed")
                )
                st.plotly_chart(
                    chart_layout(fig, 440),
                    use_container_width=True
                )

            st.dataframe(
                restaurant_sentiment_df,
                use_container_width=True,
                hide_index=True
            )
        else:
            st.info("Restaurant-wise sentiment summary is unavailable.")

        st.caption(
            "VADER is a lexicon-based sentiment tool. It may not fully "
            "understand sarcasm, local expressions or review context."
        )

# =========================================================
# 11. RATING INSIGHTS
# =========================================================

elif page == "⭐ Rating Insights":

    section("⭐ Customer Rating Intelligence")

    if "Rating" not in rating_df.columns:
        st.warning("Rating dataset is unavailable.")
    else:
        df = rating_df.copy()

        df["Rating"] = pd.to_numeric(
            df["Rating"], errors="coerce"
        )
        df = df.dropna(subset=["Rating"])

        a, b, c = st.columns(3)

        with a:
            metric_card(
                "Average Rating",
                f"{df['Rating'].mean():.2f}/5",
                "Historical customer ratings",
                "⭐"
            )

        with b:
            metric_card(
                "Median Rating",
                f"{df['Rating'].median():.1f}/5",
                "Middle rating value",
                "📊"
            )

        with c:
            metric_card(
                "Total Ratings",
                f"{len(df):,}",
                "Valid numeric ratings",
                "📝"
            )

        col1, col2 = st.columns(2)

        with col1:
            fig = px.histogram(
                df,
                x="Rating",
                color_discrete_sequence=[ORANGE],
                title="Rating Frequency"
            )
            st.plotly_chart(
                chart_layout(fig),
                use_container_width=True
            )

        with col2:
            if "Restaurant" in df.columns:
                top = (
                    df.groupby("Restaurant")["Rating"]
                    .agg(["mean", "count"])
                    .reset_index()
                )

                top = top[top["count"] >= 20]
                top = top.sort_values(
                    "mean", ascending=False
                ).head(10)

                fig = px.bar(
                    top,
                    x="mean",
                    y="Restaurant",
                    orientation="h",
                    color="mean",
                    color_continuous_scale="RdYlGn",
                    title="Top Rated Restaurants (Minimum 20 Reviews)"
                )
                fig.update_layout(
                    yaxis=dict(autorange="reversed")
                )
                st.plotly_chart(
                    chart_layout(fig, 420),
                    use_container_width=True
                )

        section("Rating Data")

        st.dataframe(
            df.head(100),
            use_container_width=True,
            hide_index=True
        )

# =========================================================
# 12. AI REVIEW PREDICTOR
# =========================================================

elif page == "🤖 AI Review Predictor":

    section("🤖 AI-Powered Customer Review Predictor")

    st.markdown("""
    <div class="info-card">
        <h3 style="color:#FF6975;">Understand the customer's experience.</h3>
        <p>
        Enter a restaurant review and let the trained Machine Learning
        model predict whether the review expresses a Positive,
        Neutral or Negative rating category.
        </p>
        <p style="color:#AEB2C3;font-size:12px;">
        TF-IDF + Logistic Regression | Three-class classification
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.write("")

    review = st.text_area(
        "✍️ Enter your restaurant review",
        placeholder=(
            "Example: The food was delicious, the staff was friendly "
            "and the service was excellent."
        ),
        height=160
    )

    if st.button(
        "✨ ANALYZE CUSTOMER REVIEW",
        use_container_width=True
    ):

        if not review.strip():
            st.warning("Please enter a review first.")

        elif model is None:
            st.error("The trained ML model could not be loaded.")

        else:
            with st.spinner("AI is analyzing the review..."):

                prediction = model.predict([review])[0]
                probabilities = model.predict_proba([review])[0]

                classifier = model.named_steps["classifier"]
                classes = classifier.classes_

                probability_dict = {
                    category: float(probability)
                    for category, probability in zip(
                        classes, probabilities
                    )
                }

            if prediction == "Positive":
                css_class = "result-positive"
                emoji = "😊"
                description = "The review expresses a positive experience."

            elif prediction == "Negative":
                css_class = "result-negative"
                emoji = "😞"
                description = "The review expresses a negative experience."

            else:
                css_class = "result-neutral"
                emoji = "😐"
                description = "The review expresses a neutral experience."

            st.markdown(
                f"""
                <div class="{css_class}">
                    <h2>{emoji} {prediction}</h2>
                    <p style="color:white;">{description}</p>
                </div>
                """,
                unsafe_allow_html=True
            )

            st.write("")

            probability = probability_dict[prediction]

            st.metric(
                "Probability assigned to predicted category",
                f"{probability*100:.2f}%"
            )

            st.caption(
                "Model-estimated probabilities are not guaranteed "
                "or necessarily calibrated confidence scores."
            )

            section("📊 Category Probability Breakdown")

            order = ["Negative", "Neutral", "Positive"]

            for category in order:
                value = probability_dict.get(category, 0.0)

                st.write(
                    f"**{category} — {value*100:.2f}%**"
                )
                st.progress(value)

            with st.expander("View submitted review"):
                st.write(review)

# =========================================================
# 13. REPORTS AND ABOUT
# =========================================================

elif page == "📄 Reports & About":

    section("📄 Project Reports")

    st.markdown("""
    <div class="info-card">
        <h3 style="color:#FF6975;">Zomato Restaurant Analytics Report</h3>
        <p>
        Explore the PDF report containing the project's analytical
        findings, customer sentiment results and Machine Learning
        evaluation.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.write("")

    if os.path.exists(REPORT_PATH):
        with open(REPORT_PATH, "rb") as pdf:
            st.download_button(
                "📥 DOWNLOAD COMPLETE PDF REPORT",
                data=pdf.read(),
                file_name="Zomato_Analytics_Report.pdf",
                mime="application/pdf",
                use_container_width=True
            )
    else:
        st.warning(
            "PDF report not found. Run python generate_report.py first."
        )

    section("📌 About the Project")

    st.markdown("""
    ### Zomato Restaurant Analytics, Customer Sentiment Analysis
    ### and Rating Prediction

    **Project objectives**

    - Analyze historical restaurant information.
    - Perform exploratory data analysis.
    - Understand customer opinions using VADER.
    - Predict review rating categories using Machine Learning.
    - Build an interactive analytics dashboard.

    **Technologies**

    - Python
    - Pandas and NumPy
    - Matplotlib and Seaborn
    - Plotly
    - Scikit-learn
    - TF-IDF
    - Logistic Regression
    - VADER Sentiment Analysis
    - Streamlit
    - ReportLab

    **Machine Learning evaluation**

    | Metric | Result |
    |---|---:|
    | Accuracy | 78.07% |
    | Macro Precision | 67.89% |
    | Macro Recall | 70.70% |
    | Macro F1 | 68.93% |
    | Weighted F1 | 79.05% |

    The model was evaluated on held-out restaurants, not on a random
    review split. Results describe this historical test dataset and
    do not guarantee performance on future restaurants or reviews.
    """)

    st.info(
        "Dataset period: May 2016 to May 2019. "
        "The findings should not be interpreted as current restaurant ratings."
    )

# =========================================================
# 14. FOOTER
# =========================================================

st.markdown("""
<div class="footer">
    🍽️ Zomato Restaurant Intelligence Studio<br>
    Built with Python • Machine Learning • NLP • Streamlit<br>
    Historical data analytics | Academic Project
</div>
""", unsafe_allow_html=True)
