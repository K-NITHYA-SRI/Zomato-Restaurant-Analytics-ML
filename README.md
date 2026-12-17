# Zomato Restaurant Analytics, Customer Sentiment Analysis and Rating Prediction

## Project Overview

This project analyzes Hyderabad restaurant data using Python, Machine Learning, and Natural Language Processing (NLP).

It combines restaurant metadata and historical customer reviews to explore restaurant ratings, analyze customer sentiment, and predict rating categories from review text.

An interactive Streamlit dashboard provides visual analytics, restaurant-level insights, review predictions, and PDF report downloads.

## Objectives

- Clean and preprocess restaurant and customer review datasets.
- Perform Exploratory Data Analysis (EDA).
- Analyze customer sentiment using VADER.
- Build a Machine Learning model to predict rating categories.
- Develop an interactive Streamlit dashboard.
- Generate a downloadable PDF analytics report.

## Technologies Used

- **Programming:** Python
- **Data Analysis:** Pandas, NumPy
- **Visualization:** Matplotlib, Seaborn, Plotly
- **NLP:** VADER Sentiment Analysis, TF-IDF
- **Machine Learning:** Scikit-learn, Logistic Regression
- **Web Application:** Streamlit
- **PDF Generation:** ReportLab
- **Model Persistence:** Joblib

## Dataset

The project uses two datasets:

1. Restaurant names and metadata.
2. Customer restaurant reviews.

Dataset overview:
- 105 restaurants in the metadata dataset.
- 10,000 original customer review records.
- 7,446 unique reviewers.
- 100 restaurants represented in the review dataset.

The review data covers May 2016 to May 2019. Therefore, the findings represent historical dataset patterns and should not be interpreted as current restaurant performance.

## Project Workflow

### 1. Data Cleaning and Preprocessing
- Handled missing and duplicate records.
- Cleaned restaurant names and review text.
- Converted rating and cost fields into appropriate numeric formats.
- Parsed review dates.
- Prepared separate datasets for analysis, sentiment analysis, and rating prediction.

### 2. Exploratory Data Analysis
Created visualizations for:
- Restaurant cost distribution.
- Customer rating distribution.
- Top-rated restaurants.
- Most-reviewed restaurants.
- Cuisine frequency.
- Restaurant collections.
- Monthly review activity.
- Review length distribution.

### 3. Customer Sentiment Analysis

Applied VADER to analyze customer review text and classify reviews as Positive, Negative, or Neutral.

Results:

| Sentiment | Reviews | Percentage |
|---|---:|---:|
| Positive | 7,392 | 74.25% |
| Negative | 1,846 | 18.54% |
| Neutral | 717 | 7.20% |

### 4. Machine Learning – Rating Category Prediction

Developed a text classification pipeline using:
- TF-IDF vectorization.
- Logistic Regression.
- Restaurant-grouped train/test splitting.

Rating categories:
- Negative: Rating below 3.
- Neutral: Rating equal to 3.
- Positive: Rating above 3.

Model results on the held-out restaurant test set:

| Metric | Result |
|---|---:|
| Accuracy | 78.07% |
| Macro Precision | 67.89% |
| Macro Recall | 70.70% |
| Macro F1-score | 68.93% |
| Weighted F1-score | 79.05% |

The model was evaluated on restaurants not included in the training set to reduce restaurant-level data leakage.

### 5. Interactive Streamlit Dashboard

The application includes:
- Dashboard overview.
- Restaurant analysis.
- Customer sentiment analysis.
- Rating analysis.
- Customer review prediction.
- Project information.
- PDF report download.

### 6. PDF Report Generation

Generated a PDF analytics report using ReportLab containing project findings, sentiment analysis, and Machine Learning evaluation results.

## Project Structure

```text
Zomato_ML_Capstone/
│
├── data/
│   └── processed/
│
├── visualizations/
│
├── sentiment_analysis/
│
├── machine_learning/
│
├── models/
│
├── reports/
│   └── Zomato_Analytics_Report.pdf
│
├── main.py
├── app.py
├── generate_report.py
└── README.md
```

## How to Run the Project

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd Zomato_ML_Capstone
```

### 2. Install dependencies

```bash
pip install pandas numpy matplotlib seaborn scipy scikit-learn joblib vaderSentiment wordcloud streamlit plotly reportlab
```

### 3. Run the Streamlit application

```bash
python -m streamlit run app.py
```

### 4. Generate the PDF report

```bash
python generate_report.py
```

## Key Learning Outcomes

- Data preprocessing and exploratory analysis.
- Working with real-world customer review datasets.
- NLP-based sentiment classification.
- TF-IDF feature extraction.
- Machine Learning model development and evaluation.
- Group-aware model validation.
- Interactive dashboard development.
- Automated PDF report generation.

## Limitations

- The dataset contains historical reviews from 2016–2019.
- VADER may not accurately interpret sarcasm, context, or local expressions.
- Rating categories are derived from customer-provided ratings.
- Model performance on new restaurants or future reviews may differ from the reported test results.

## Future Enhancements

- Advanced transformer-based sentiment analysis.
- Aspect-based sentiment analysis for food, service, and ambience.
- Restaurant recommendation system.
- More extensive model comparison and hyperparameter tuning.
- Integration with updated restaurant datasets.

## Author

Computer Engineering Student

**Project:** Zomato Restaurant Analytics, Customer Sentiment Analysis and Rating Prediction