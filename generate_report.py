
import os
import pandas as pd

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    Image,
    PageBreak
)

# ==================================================
# 1. PROJECT PATHS
# ==================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

SENTIMENT_PATH = os.path.join(
    BASE_DIR, "sentiment_analysis",
    "customer_sentiment_results.csv"
)

RATING_PATH = os.path.join(
    BASE_DIR, "data", "processed",
    "reviews_for_rating_analysis.csv"
)

RESTAURANT_SENTIMENT_PATH = os.path.join(
    BASE_DIR, "sentiment_analysis",
    "restaurant_wise_sentiment.csv"
)

MODEL_METRICS_PATH = os.path.join(
    BASE_DIR, "machine_learning",
    "model_metrics.csv"
)

CLASSIFICATION_PATH = os.path.join(
    BASE_DIR, "machine_learning",
    "classification_report.csv"
)

VISUALIZATION_DIR = os.path.join(
    BASE_DIR, "visualizations"
)

SENTIMENT_DIR = os.path.join(
    BASE_DIR, "sentiment_analysis"
)

OUTPUT_DIR = os.path.join(BASE_DIR, "reports")

os.makedirs(OUTPUT_DIR, exist_ok=True)

PDF_PATH = os.path.join(
    OUTPUT_DIR,
    "Zomato_Analytics_Report.pdf"
)

# ==================================================
# 2. LOAD DATA
# ==================================================

print("Loading project data...")

sentiment = pd.read_csv(SENTIMENT_PATH)
ratings = pd.read_csv(RATING_PATH)
restaurant_sentiment = pd.read_csv(
    RESTAURANT_SENTIMENT_PATH
)
metrics = pd.read_csv(MODEL_METRICS_PATH)
classification = pd.read_csv(CLASSIFICATION_PATH)

# ==================================================
# 3. CALCULATE STATISTICS
# ==================================================

total_reviews = len(sentiment)

total_restaurants = sentiment["Restaurant"].nunique()

sentiment_counts = sentiment["Sentiment"].value_counts()

positive = int(sentiment_counts.get("Positive", 0))
negative = int(sentiment_counts.get("Negative", 0))
neutral = int(sentiment_counts.get("Neutral", 0))

average_rating = ratings["Rating"].mean()

rating_counts = ratings["Rating"].value_counts().sort_index()

top_rated = (
    ratings.groupby("Restaurant")
    .agg(
        Average_Rating=("Rating", "mean"),
        Review_Count=("Rating", "count")
    )
    .reset_index()
)

top_rated = (
    top_rated[top_rated["Review_Count"] >= 20]
    .sort_values("Average_Rating", ascending=False)
    .head(10)
)

top_sentiment = (
    restaurant_sentiment
    .sort_values("Average_Sentiment", ascending=False)
    .head(10)
)

model_row = metrics[
    metrics["Model"] == "TF-IDF + Logistic Regression"
].iloc[0]

accuracy = model_row["Accuracy"]
macro_f1 = model_row["Macro_F1"]

# ==================================================
# 4. PDF DOCUMENT SETUP
# ==================================================

doc = SimpleDocTemplate(
    PDF_PATH,
    pagesize=A4,
    rightMargin=45,
    leftMargin=45,
    topMargin=45,
    bottomMargin=45
)

styles = getSampleStyleSheet()

title_style = ParagraphStyle(
    "ProjectTitle",
    parent=styles["Title"],
    fontSize=23,
    leading=30,
    textColor=colors.HexColor("#D62828"),
    alignment=1,
    spaceAfter=20
)

heading_style = ParagraphStyle(
    "SectionHeading",
    parent=styles["Heading2"],
    fontSize=15,
    textColor=colors.HexColor("#B22222"),
    spaceBefore=15,
    spaceAfter=10
)

body_style = ParagraphStyle(
    "ReportBody",
    parent=styles["BodyText"],
    fontSize=9,
    leading=14,
    spaceAfter=8
)

story = []

# ==================================================
# 5. COVER PAGE
# ==================================================

story.append(Spacer(1, 1.2 * inch))

story.append(
    Paragraph(
        "ZOMATO RESTAURANT ANALYTICS",
        title_style
    )
)

story.append(
    Paragraph(
        "Customer Sentiment Analysis and Rating Prediction",
        styles["Heading2"]
    )
)

story.append(Spacer(1, 0.5 * inch))

story.append(
    Paragraph(
        "PROJECT REPORT",
        ParagraphStyle(
            "CoverSubtitle",
            parent=styles["Heading1"],
            alignment=1,
            textColor=colors.HexColor("#444444")
        )
    )
)

story.append(Spacer(1, 0.4 * inch))

story.append(
    Paragraph(
        "A data analytics and machine learning project "
        "using historical restaurant metadata and customer reviews.",
        body_style
    )
)

story.append(Spacer(1, 1.5 * inch))

story.append(
    Paragraph(
        "Technologies: Python | Pandas | Scikit-learn | "
        "VADER | TF-IDF | Logistic Regression | Streamlit",
        body_style
    )
)

story.append(PageBreak())

# ==================================================
# 6. PROJECT OVERVIEW
# ==================================================

story.append(
    Paragraph("1. Project Overview", heading_style)
)

overview = """
The project analyzes historical restaurant metadata and customer
reviews to identify patterns in customer feedback. It combines
exploratory data analysis, lexicon-based sentiment analysis,
machine learning and interactive visualization.

The rating prediction model classifies review text into Negative,
Neutral and Positive categories based on historical numeric ratings.
"""

story.append(Paragraph(overview, body_style))

overview_table = [
    ["Dataset Metric", "Value"],
    ["Reviews analyzed for sentiment", f"{total_reviews:,}"],
    ["Restaurants analyzed", str(total_restaurants)],
    ["Reviews with numeric ratings", f"{len(ratings):,}"],
    ["Average customer rating", f"{average_rating:.2f}/5"]
]

table = Table(overview_table, colWidths=[280, 160])

table.setStyle(TableStyle([
    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#D62828")),
    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
    ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
    ("PADDING", (0, 0), (-1, -1), 8)
]))

story.append(table)

# ==================================================
# 7. SENTIMENT ANALYSIS
# ==================================================

story.append(
    Paragraph("2. Customer Sentiment Analysis", heading_style)
)

story.append(
    Paragraph(
        "VADER was used to calculate sentiment scores from customer "
        "review text. Reviews were grouped into Positive, Negative "
        "and Neutral categories.",
        body_style
    )
)

sentiment_table = [
    ["Sentiment", "Number of Reviews", "Percentage"],
    [
        "Positive",
        f"{positive:,}",
        f"{positive / total_reviews * 100:.2f}%"
    ],
    [
        "Negative",
        f"{negative:,}",
        f"{negative / total_reviews * 100:.2f}%"
    ],
    [
        "Neutral",
        f"{neutral:,}",
        f"{neutral / total_reviews * 100:.2f}%"
    ]
]

table = Table(sentiment_table, colWidths=[150, 150, 140])

table.setStyle(TableStyle([
    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#D62828")),
    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
    ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
    ("PADDING", (0, 0), (-1, -1), 8)
]))

story.append(table)

story.append(Spacer(1, 15))

# Add sentiment distribution chart

chart_path = os.path.join(
    SENTIMENT_DIR,
    "01_sentiment_distribution.png"
)

if os.path.exists(chart_path):
    story.append(Image(chart_path, width=5.5*inch, height=3.2*inch))

# ==================================================
# 8. RATING ANALYSIS
# ==================================================

story.append(
    Paragraph("3. Customer Rating Analysis", heading_style)
)

story.append(
    Paragraph(
        f"The average numeric rating in the analyzed dataset "
        f"was {average_rating:.2f} out of 5. "
        "Ratings were examined to understand their frequency "
        "and distribution.",
        body_style
    )
)

rating_table = [["Rating", "Number of Reviews"]]

for rating, count in rating_counts.items():
    rating_table.append([str(rating), f"{count:,}"])

table = Table(rating_table, colWidths=[220, 220])

table.setStyle(TableStyle([
    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#D62828")),
    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
    ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
    ("PADDING", (0, 0), (-1, -1), 6)
]))

story.append(table)

# ==================================================
# 9. TOP RATED RESTAURANTS
# ==================================================

story.append(
    Paragraph("4. Top Rated Restaurants", heading_style)
)

top_table = [
    ["Restaurant", "Average Rating", "Review Count"]
]

for _, row in top_rated.iterrows():
    top_table.append([
        str(row["Restaurant"]),
        f"{row['Average_Rating']:.2f}",
        str(int(row["Review_Count"]))
    ])

table = Table(top_table, colWidths=[260, 100, 100])

table.setStyle(TableStyle([
    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#D62828")),
    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
    ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
    ("PADDING", (0, 0), (-1, -1), 6)
]))

story.append(table)

# ==================================================
# 10. RESTAURANT SENTIMENT
# ==================================================

story.append(
    Paragraph("5. Restaurant-wise Sentiment Analysis", heading_style)
)

restaurant_table = [
    ["Restaurant", "Average Sentiment", "Reviews"]
]

for _, row in top_sentiment.iterrows():
    restaurant_table.append([
        str(row["Restaurant"]),
        f"{row['Average_Sentiment']:.3f}",
        str(int(row["Review_Count"]))
    ])

table = Table(
    restaurant_table,
    colWidths=[260, 100, 100],
    repeatRows=1
)

table.setStyle(TableStyle([
    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#D62828")),
    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
    ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
    ("PADDING", (0, 0), (-1, -1), 6)
]))

story.append(table)

# ==================================================
# 11. MACHINE LEARNING RESULTS
# ==================================================

story.append(
    Paragraph("6. Machine Learning Model", heading_style)
)

ml_text = f"""
The project uses a TF-IDF vectorization pipeline combined with
Logistic Regression to predict review rating categories.

The evaluation was performed using a restaurant-grouped holdout:
80 restaurants for training and 20 unseen restaurants for testing.

Model Accuracy: {accuracy * 100:.2f}%<br/>
Macro F1-score: {macro_f1 * 100:.2f}%
"""

story.append(Paragraph(ml_text, body_style))

classification_table = [
    ["Category", "Precision", "Recall", "F1-score"]
]

for category in ["Negative", "Neutral", "Positive"]:
    row = classification[
        classification["Unnamed: 0"] == category
    ]

    if not row.empty:
        record = row.iloc[0]

        classification_table.append([
            category,
            f"{record['precision']:.2f}",
            f"{record['recall']:.2f}",
            f"{record['f1-score']:.2f}"
        ])

table = Table(
    classification_table,
    colWidths=[120, 110, 110, 110]
)

table.setStyle(TableStyle([
    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#D62828")),
    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
    ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
    ("PADDING", (0, 0), (-1, -1), 7)
]))

story.append(table)

# ==================================================
# 12. LIMITATIONS
# ==================================================

story.append(
    Paragraph("7. Limitations", heading_style)
)

limitations = """
1. The source reviews are historical, covering 2016 to 2019.
2. VADER is lexicon-based and may not understand sarcasm,
   local expressions or context.
3. Rating categories are derived from customer-provided ratings.
4. Neutral review classification is less effective than
   positive and negative classification.
5. Results should not be interpreted as current restaurant
   rankings or causal explanations of customer satisfaction.
"""

story.append(Paragraph(limitations, body_style))

# ==================================================
# 13. CONCLUSION
# ==================================================

story.append(
    Paragraph("8. Conclusion", heading_style)
)

conclusion = """
The project demonstrates how historical restaurant reviews can
be processed and analyzed using data analytics, sentiment
analysis and machine learning techniques. The interactive
application provides a way to explore restaurant feedback and
predict rating categories from review text.

The project combines data preparation, visualization, model
evaluation and application development into one integrated
workflow.
"""

story.append(Paragraph(conclusion, body_style))

# ==================================================
# 14. BUILD PDF
# ==================================================

print("Generating PDF report...")

doc.build(story)

print("\n" + "=" * 55)
print("PDF REPORT GENERATED SUCCESSFULLY!")
print("=" * 55)

print("Report location:")
print(PDF_PATH)
