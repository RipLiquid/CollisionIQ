import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)


# -----------------------------------
# 1. Load data
# -----------------------------------

df = pd.read_csv(
    "data/processed/traffic_collisions_clean.csv"
)


# -----------------------------------
# 2. Create target
# -----------------------------------

df["TARGET"] = (
    df["INJURY_COLLISIONS"] == "YES"
).astype(int)


# -----------------------------------
# 3. Feature engineering
# -----------------------------------

df["WEEKEND"] = (
    df["OCC_DOW"]
    .isin(["Saturday", "Sunday"])
).astype(int)


df["NIGHT"] = (
    (df["OCC_HOUR"] >= 20) |
    (df["OCC_HOUR"] <= 5)
).astype(int)


df["RUSH_HOUR"] = (
    df["OCC_HOUR"]
    .isin([
        7, 8, 9,
        15, 16, 17, 18
    ])
).astype(int)


# Treat hour as a category
df["HOUR_CATEGORY"] = (
    df["OCC_HOUR"].astype(str)
)


# -----------------------------------
# 4. Select features
# -----------------------------------

features = [
    "HOUR_CATEGORY",
    "OCC_MONTH",
    "OCC_DOW",
    "DIVISION",
    "NEIGHBOURHOOD_158",
    "WEEKEND",
    "NIGHT",
    "RUSH_HOUR",
    "AUTOMOBILE",
    "MOTORCYCLE",
    "PASSENGER",
    "BICYCLE",
    "PEDESTRIAN"
]


X = df[features]

y = df["TARGET"]


# -----------------------------------
# 5. Split data
# -----------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# -----------------------------------
# 6. Feature types
# -----------------------------------

numeric_features = [
    "WEEKEND",
    "NIGHT",
    "RUSH_HOUR"
]


categorical_features = [
    "HOUR_CATEGORY",
    "OCC_MONTH",
    "OCC_DOW",
    "DIVISION",
    "NEIGHBOURHOOD_158",
    "AUTOMOBILE",
    "MOTORCYCLE",
    "PASSENGER",
    "BICYCLE",
    "PEDESTRIAN"
]


# -----------------------------------
# 7. Preprocessing
# -----------------------------------

preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            "passthrough",
            numeric_features
        ),
        (
            "cat",
            OneHotEncoder(
                handle_unknown="ignore"
            ),
            categorical_features
        )
    ]
)


# -----------------------------------
# 8. Logistic Regression
# -----------------------------------

model = Pipeline(
    steps=[
        (
            "preprocessor",
            preprocessor
        ),
        (
            "classifier",
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                solver="saga"
            )
        )
    ]
)


print("Training feature-engineered model...")

model.fit(
    X_train,
    y_train
)


# -----------------------------------
# 9. Predictions
# -----------------------------------

predictions = model.predict(
    X_test
)

probabilities = model.predict_proba(
    X_test
)[:, 1]


# -----------------------------------
# 10. Evaluation
# -----------------------------------

accuracy = accuracy_score(
    y_test,
    predictions
)

precision = precision_score(
    y_test,
    predictions
)

recall = recall_score(
    y_test,
    predictions
)

f1 = f1_score(
    y_test,
    predictions
)

roc_auc = roc_auc_score(
    y_test,
    probabilities
)


print("\n=== FEATURE-ENGINEERED MODEL ===")

print(f"Accuracy:  {accuracy:.3f}")
print(f"Precision: {precision:.3f}")
print(f"Recall:    {recall:.3f}")
print(f"F1 Score:  {f1:.3f}")
print(f"ROC-AUC:   {roc_auc:.3f}")


print("\n=== CONFUSION MATRIX ===")

print(
    confusion_matrix(
        y_test,
        predictions
    )
)