# 🍽️ Zomato Restaurant Analytics, Customer Sentiment Analysis & Rating Prediction

An end-to-end Data Analytics and Machine Learning project that explores Hyderabad restaurant data, analyzes customer opinions, predicts review rating categories, and presents insights through an interactive Streamlit dashboard.

## 📌 Project Overview

This project uses restaurant metadata and historical customer reviews from Zomato to perform data cleaning, exploratory data analysis, customer sentiment analysis, and machine learning-based rating category prediction.

The project also includes an interactive dashboard that allows users to explore restaurant insights, visualize customer sentiment, analyze rating patterns, and predict the sentiment category of a new review.

**Project Type:** Data Analytics | Machine Learning | NLP | Interactive Dashboard

## 🎯 Objectives

- Analyze restaurant metadata, cuisines, recorded costs, and customer ratings.
- Perform data cleaning and exploratory data analysis.
- Understand customer opinions using VADER sentiment analysis.
- Build a machine learning model to classify reviews into rating categories.
- Develop an interactive dashboard using Streamlit and Plotly.
- Generate a PDF report containing important project findings.

## 🛠️ Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Analysis | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn, Plotly |
| Natural Language Processing | VADER Sentiment |
| Machine Learning | Scikit-learn |
| Text Feature Extraction | TF-IDF |
| Classification Algorithm | Logistic Regression |
| Model Serialization | Joblib |
| Web Application | Streamlit |
| PDF Report | ReportLab |
| Development Environment | Visual Studio Code |
| Version Control | Git & GitHub |

## 📂 Dataset Description

The project uses two CSV datasets:

1. **Restaurant Metadata**
   - Restaurant names
   - Recorded cost
   - Cuisines
   - Collections
   - Restaurant links
   - Timings

2. **Restaurant Customer Reviews**
   - Restaurant names
   - Reviewer information
   - Review text
   - Customer ratings
   - Review metadata
   - Review timestamps
   - Picture information

### Dataset Summary

| Dataset | Records |
|---|---:|
| Restaurant Metadata | 105 |
| Customer Reviews | 10,000 |
| Unique Restaurants in Reviews | 100 |
| Unique Reviewers | 7,446 |

The review dataset contains historical records from May 2016 to May 2019. Therefore, the analysis represents historical dataset patterns, not current restaurant performance.

Raw datasets are not included in this repository. Place the original CSV files in the `data/` directory before running the project.

## ⚙️ Project Workflow

### 1. Data Collection and Inspection
- Loaded both CSV datasets using Pandas.
- Examined dataset dimensions, columns, missing values, duplicates, and data types.
- Identified matching and unmatched restaurant records.

### 2. Data Cleaning and Preprocessing
- Handled missing and inconsistent values.
- Removed duplicate review records.
- Converted recorded cost and ratings into numeric formats.
- Cleaned and normalized review text.
- Parsed review timestamps into date values.
- Created processed datasets for analysis.

### 3. Exploratory Data Analysis (EDA)

Performed analysis of:
- Recorded restaurant cost distribution.
- Customer rating distribution.
- Top-rated restaurants.
- Most-reviewed restaurants in the dataset.
- Cuisine frequency.
- Restaurant collections.
- Monthly review activity.
- Customer review length distribution.

Generated visualizations and summary CSV files.

### 4. Customer Sentiment Analysis

Implemented VADER sentiment analysis to evaluate customer review text.

Each review is classified into one of three categories:

- Positive
- Negative
- Neutral

Generated sentiment scores, restaurant-wise summaries, word clouds, and visualizations.

### 5. Machine Learning – Rating Category Prediction

Developed a text classification pipeline using:

- TF-IDF Vectorization
- Unigrams and Bigrams
- Logistic Regression
- Class Weight Balancing
- Dummy Classifier Baseline

The model predicts rating categories based on review text:

| Category | Rating Condition |
|---|---|
| Negative | Rating below 3 |
| Neutral | Rating equal to 3 |
| Positive | Rating above 3 |

A restaurant-grouped train-test split was used to keep reviews from the same restaurant out of both training and testing sets.

### 6. Interactive Streamlit Dashboard

Developed an interactive dashboard with six sections:

1. **Overview** – Project KPIs and overall analytical insights.
2. **Restaurant Explorer** – Explore restaurant information and comparisons.
3. **Customer Sentiment** – View positive, negative, and neutral sentiment patterns.
4. **Rating Insights** – Analyze customer rating distributions and restaurant ratings.
5. **AI Review Predictor** – Enter a customer review and predict its rating category.
6. **Reports & About** – Access the generated PDF report and project information.

### 7. PDF Report Generation

Generated a PDF report containing key analytical findings, sentiment results, machine learning performance, and project insights.

## 📊 Key Results

### Customer Sentiment Analysis

| Sentiment | Reviews | Percentage |
|---|---:|---:|
| Positive | 7,392 | 74.25% |
| Negative | 1,846 | 18.54% |
| Neutral | 717 | 7.20% |
| **Total** | **9,955** | **100%** |

Average VADER compound sentiment score: **0.4767**

### Machine Learning Model Performance

The Logistic Regression model was evaluated on a held-out group of restaurants.

| Metric | Result |
|---|---:|
| Accuracy | 78.07% |
| Macro Precision | 67.89% |
| Macro Recall | 70.70% |
| Macro F1-Score | 68.93% |
| Weighted F1-Score | 79.05% |

**Baseline Accuracy:** 62.29%

The model performed better than the majority-class baseline on the held-out restaurant test set.

These results describe performance on this dataset and do not guarantee the same performance on new platforms or future reviews.

## 📁 Project Structure

```text
Zomato_ML_Capstone/
│
├── data/
│   └── processed/
│       ├── cleaned_restaurant_metadata.csv
│       ├── cleaned_restaurant_reviews.csv
│       ├── metadata_for_analysis.csv
│       ├── reviews_for_rating_analysis.csv
│       └── reviews_for_sentiment_analysis.csv
│
├── visualizations/
│   ├── 01_cost_distribution.png
│   ├── 02_rating_distribution.png
│   ├── 03_top_rated_restaurants.png
│   ├── 04_most_reviewed_restaurants.png
│   ├── 05_cuisine_analysis.png
│   ├── 06_collection_analysis.png
│   ├── 07_monthly_review_activity.png
│   └── 08_review_length_distribution.png
│
├── sentiment_analysis/
│   ├── sentiment_summary.csv
│   ├── restaurant_wise_sentiment.csv
│   └── sentiment visualizations
│
├── machine_learning/
│   ├── classification_report.csv
│   ├── model_metrics.csv
│   └── confusion_matrix.png
│
├── models/
│   └── zomato_rating_category_model.pkl
│
├── reports/
│   └── Zomato_Analytics_Report.pdf
│
├── app.py
├── main.py
├── generate_report.py
├── requirements.txt
├── README.md
└── .gitignore
```

*Note: Customer-level review data, raw datasets, and some generated intermediate files are excluded from version control.*

## 🚀 How to Run the Project

### Prerequisites

- Python 3.12
- Visual Studio Code
- Git

### Step 1: Clone the Repository

```bash
git clone https://github.com/K-NITHYA-SRI/Zomato-Restaurant-Analytics-ML.git
```

### Step 2: Navigate to the Project

```bash
cd Zomato-Restaurant-Analytics-ML
```

### Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

### Step 4: Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### Step 5: Add the Datasets

Place the two original CSV files inside the `data/` directory:

- `Zomato Restaurant names and Metadata.csv`
- `Zomato Restaurant reviews.csv`

### Step 6: Run the Analysis

```bash
python main.py
```

The script runs the analysis stage configured in `main.py`. The processed files and required outputs must be generated before launching the dashboard.

### Step 7: Launch the Dashboard

```bash
python -m streamlit run app.py
```

The application will open in your browser.

### Step 8: Generate the PDF Report

```bash
python generate_report.py
```

The report will be saved inside the `reports/` directory.

## ⚠️ Limitations

- The dataset contains historical reviews from 2016–2019.
- VADER is a lexicon-based sentiment analyzer and may not accurately understand sarcasm, context, or local expressions.
- Customer ratings are subjective opinions.
- The machine learning model predicts rating categories from review text; it does not predict a restaurant's actual quality.
- Restaurant-grouped evaluation reduces data leakage, but results may vary on entirely new data sources.
- Recorded cost values are analyzed as provided; their exact pricing definition has not been independently verified.

## 🔮 Future Enhancements

- Integrate transformer-based sentiment analysis models.
- Explore advanced NLP architectures such as BERT.
- Add aspect-based sentiment analysis for food, service, ambience, and pricing.
- Incorporate larger and more recent datasets.
- Deploy the dashboard to a cloud platform.
- Add more advanced restaurant recommendation capabilities.

## 👩‍💻 Author

**K Nithya Sri**

B.Tech – Computer Engineering

GitHub: [K-NITHYA-SRI](https://github.com/K-NITHYA-SRI)

## ⭐ Acknowledgements

This project was developed as an end-to-end academic and practical learning project using Python, data analytics, natural language processing, machine learning, and interactive dashboard technologies.