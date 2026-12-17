
import os
import warnings
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

warnings.filterwarnings("ignore")

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_PATH = os.path.join(
    BASE_DIR,
    "data",
    "processed",
    "reviews_for_rating_analysis.csv"
)

OUTPUT_DIR = os.path.join(BASE_DIR, "machine_learning")
MODEL_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

print("=" * 65)
print("ZOMATO RESTAURANT RATING CATEGORY PREDICTION")
print("=" * 65)

# --------------------------------------------------
# 2. LOAD DATASET
# --------------------------------------------------

print("\nSTEP 1: Loading the processed review dataset...")

df = pd.read_csv(DATA_PATH)

required_columns = ["Review_Clean", "Rating", "Restaurant_Key", "Restaurant"]

missing_columns = [
    column for column in required_columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Required columns are missing from the dataset: {missing_columns}"
    )

df["Rating"] = pd.to_numeric(df["Rating"], errors="coerce")
df["Review_Clean"] = df["Review_Clean"].fillna("").astype(str).str.strip()
df["Restaurant_Key"] = df["Restaurant_Key"].fillna("").astype(str).str.strip()

df = df.dropna(subset=["Rating"])
df = df[
    (df["Rating"].between(1, 5))
    & (df["Review_Clean"] != "")
    & (df["Restaurant_Key"] != "")
].copy()

print("Dataset loaded successfully!")
print("Usable reviews:", len(df))
print("Unique restaurants:", df["Restaurant_Key"].nunique())

# --------------------------------------------------
# 3. CREATE RATING CATEGORIES
# --------------------------------------------------

print("\nSTEP 2: Creating rating categories...")

def categorize_rating(rating):
    if rating < 3:
        return "Negative"
    elif rating == 3:
        return "Neutral"
    else:
        return "Positive"

df["Rating_Category"] = df["Rating"].apply(categorize_rating)

class_order = ["Negative", "Neutral", "Positive"]

print("\nRating category distribution:")
print(df["Rating_Category"].value_counts().reindex(class_order))

# --------------------------------------------------
# 4. PREPARE FEATURES AND TARGET
# --------------------------------------------------

print("\nSTEP 3: Preparing text data and target labels...")

X = df["Review_Clean"]
y = df["Rating_Category"]
groups = df["Restaurant_Key"]

# Split by restaurant so reviews from the same restaurant
# cannot appear in both training and testing datasets.

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_indices, test_indices = next(
    splitter.split(X, y, groups=groups)
)

X_train = X.iloc[train_indices]
X_test = X.iloc[test_indices]

y_train = y.iloc[train_indices]
y_test = y.iloc[test_indices]

train_restaurants = set(groups.iloc[train_indices])
test_restaurants = set(groups.iloc[test_indices])

overlap = train_restaurants.intersection(test_restaurants)

print("\nTraining reviews:", len(X_train))
print("Testing reviews:", len(X_test))
print("Training restaurants:", len(train_restaurants))
print("Testing restaurants:", len(test_restaurants))
print("Restaurants appearing in both sets:", len(overlap))

if overlap:
    raise RuntimeError("Data leakage detected: restaurant groups overlap.")

print("\nTraining category distribution:")
print(y_train.value_counts().reindex(class_order))

print("\nTesting category distribution:")
print(y_test.value_counts().reindex(class_order))

if y_train.nunique() < 2:
    raise ValueError("Training data contains fewer than two rating categories.")

# --------------------------------------------------
# 5. BASELINE MODEL
# --------------------------------------------------

print("\nSTEP 4: Training the baseline model...")

baseline = DummyClassifier(strategy="most_frequent")
baseline.fit(X_train, y_train)

baseline_predictions = baseline.predict(X_test)

baseline_accuracy = accuracy_score(y_test, baseline_predictions)
baseline_macro_f1 = f1_score(
    y_test,
    baseline_predictions,
    labels=class_order,
    average="macro",
    zero_division=0
)

print("Baseline model trained successfully!")
print(f"Baseline Accuracy: {baseline_accuracy:.4f}")
print(f"Baseline Macro F1-score: {baseline_macro_f1:.4f}")

# --------------------------------------------------
# 6. TF-IDF + LOGISTIC REGRESSION
# --------------------------------------------------

print("\nSTEP 5: Building the machine learning pipeline...")

model = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=20000,
            min_df=2,
            max_df=0.95,
            sublinear_tf=True,
            stop_words="english"
        )
    ),
    (
        "classifier",
        LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=42
        )
    )
])

print("\nTraining the Logistic Regression model...")
model.fit(X_train, y_train)

print("Model training completed successfully!")

# --------------------------------------------------
# 7. MODEL PREDICTIONS
# --------------------------------------------------

print("\nSTEP 6: Predicting rating categories...")

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)
precision = precision_score(
    y_test,
    predictions,
    labels=class_order,
    average="macro",
    zero_division=0
)
recall = recall_score(
    y_test,
    predictions,
    labels=class_order,
    average="macro",
    zero_division=0
)
macro_f1 = f1_score(
    y_test,
    predictions,
    labels=class_order,
    average="macro",
    zero_division=0
)
weighted_f1 = f1_score(
    y_test,
    predictions,
    labels=class_order,
    average="weighted",
    zero_division=0
)

print("\nMODEL PERFORMANCE")
print("-" * 45)
print(f"Accuracy:          {accuracy:.4f}")
print(f"Macro Precision:   {precision:.4f}")
print(f"Macro Recall:      {recall:.4f}")
print(f"Macro F1-score:    {macro_f1:.4f}")
print(f"Weighted F1-score: {weighted_f1:.4f}")

# --------------------------------------------------
# 8. CLASSIFICATION REPORT
# --------------------------------------------------

print("\nSTEP 7: Generating the classification report...")

report = classification_report(
    y_test,
    predictions,
    labels=class_order,
    target_names=class_order,
    output_dict=True,
    zero_division=0
)

report_df = pd.DataFrame(report).transpose()

report_path = os.path.join(
    OUTPUT_DIR,
    "classification_report.csv"
)

report_df.to_csv(report_path)

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        predictions,
        labels=class_order,
        target_names=class_order,
        zero_division=0
    )
)

# --------------------------------------------------
# 9. SAVE MODEL METRICS
# --------------------------------------------------

metrics_df = pd.DataFrame([
    {
        "Model": "Baseline - Most Frequent",
        "Accuracy": baseline_accuracy,
        "Macro_F1": baseline_macro_f1
    },
    {
        "Model": "TF-IDF + Logistic Regression",
        "Accuracy": accuracy,
        "Macro_Precision": precision,
        "Macro_Recall": recall,
        "Macro_F1": macro_f1,
        "Weighted_F1": weighted_f1
    }
])

metrics_path = os.path.join(OUTPUT_DIR, "model_metrics.csv")
metrics_df.to_csv(metrics_path, index=False)

print("\nModel comparison:")
print(metrics_df.to_string(index=False))

# --------------------------------------------------
# 10. CONFUSION MATRIX
# --------------------------------------------------

print("\nSTEP 8: Creating the confusion matrix...")

cm = confusion_matrix(
    y_test,
    predictions,
    labels=class_order
)

plt.figure(figsize=(8, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class_order,
    yticklabels=class_order
)

plt.title("Confusion Matrix - Rating Category Prediction")
plt.xlabel("Predicted Category")
plt.ylabel("Actual Category")
plt.tight_layout()

confusion_path = os.path.join(
    OUTPUT_DIR,
    "confusion_matrix.png"
)

plt.savefig(confusion_path, dpi=300)
plt.close()

print("Confusion matrix saved!")

# --------------------------------------------------
# 11. SAVE TEST PREDICTIONS
# --------------------------------------------------

print("\nSTEP 9: Saving test predictions...")

prediction_results = df.iloc[test_indices][
    ["Restaurant", "Rating", "Rating_Category", "Review_Clean"]
].copy()

prediction_results["Predicted_Category"] = predictions
prediction_results["Correct_Prediction"] = (
    prediction_results["Rating_Category"]
    == prediction_results["Predicted_Category"]
)

prediction_path = os.path.join(
    OUTPUT_DIR,
    "test_predictions.csv"
)

prediction_results.to_csv(prediction_path, index=False)

print("Test predictions saved!")

# --------------------------------------------------
# 12. SAVE TRAINED MODEL
# --------------------------------------------------

print("\nSTEP 10: Saving the trained model...")

model_path = os.path.join(
    MODEL_DIR,
    "zomato_rating_category_model.pkl"
)

joblib.dump(model, model_path)

print("Trained model saved successfully!")

# --------------------------------------------------
# 13. TEST WITH NEW REVIEWS
# --------------------------------------------------

print("\nSTEP 11: Testing the model with sample reviews...")

sample_reviews = [
    "The food was delicious and the service was excellent.",
    "The food was terrible and the staff was very rude.",
    "The restaurant was okay and the food was average."
]

sample_predictions = model.predict(sample_reviews)

for review, predicted_category in zip(
    sample_reviews,
    sample_predictions
):
    print("\nReview:", review)
    print("Predicted rating category:", predicted_category)

# --------------------------------------------------
# 14. FINAL SUMMARY
# --------------------------------------------------

print("\n" + "=" * 65)
print("MACHINE LEARNING MODEL COMPLETED SUCCESSFULLY!")
print("=" * 65)

print("\nFinal Results:")
print("Total usable reviews:", len(df))
print("Training reviews:", len(X_train))
print("Testing reviews:", len(X_test))
print("Restaurants in training:", len(train_restaurants))
print("Restaurants in testing:", len(test_restaurants))
print(f"Model Accuracy: {accuracy:.4f}")
print(f"Model Macro F1-score: {macro_f1:.4f}")

print("\nGenerated files:")
print("1. machine_learning/classification_report.csv")
print("2. machine_learning/model_metrics.csv")
print("3. machine_learning/confusion_matrix.png")
print("4. machine_learning/test_predictions.csv")
print("5. models/zomato_rating_category_model.pkl")

print("\nYour Step 6 is complete!")
