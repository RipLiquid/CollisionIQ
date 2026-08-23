import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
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
# 1. Load cleaned dataset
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
# 3. Select model features
# -----------------------------------

features = [
    "OCC_HOUR",
    "OCC_MONTH",
    "OCC_DOW",
    "DIVISION",
    "AUTOMOBILE",
    "MOTORCYCLE",
    "PASSENGER",
    "BICYCLE",
    "PEDESTRIAN"
]


X = df[features]

y = df["TARGET"]


# -----------------------------------
# 4. Split training/test data
# -----------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


print("Training records:", len(X_train))
print("Testing records:", len(X_test))


# -----------------------------------
# 5. Define feature types
# -----------------------------------

numeric_features = [
    "OCC_HOUR"
]


categorical_features = [
    "OCC_MONTH",
    "OCC_DOW",
    "DIVISION",
    "AUTOMOBILE",
    "MOTORCYCLE",
    "PASSENGER",
    "BICYCLE",
    "PEDESTRIAN"
]


# -----------------------------------
# 6. Preprocess data
# -----------------------------------

preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            StandardScaler(),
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
# 7. Create model pipeline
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
                max_iter=500,
                class_weight="balanced",
                solver="saga"
            )
        )
    ]
)


# -----------------------------------
# 8. Train model
# -----------------------------------

print("\nTraining model...")

model.fit(
    X_train,
    y_train
)


# -----------------------------------
# 9. Make predictions
# -----------------------------------

predictions = model.predict(
    X_test
)

probabilities = model.predict_proba(
    X_test
)[:, 1]


# -----------------------------------
# 10. Evaluate model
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


print("\n=== COLLISIONIQ MODEL RESULTS ===")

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

print("\n=== THRESHOLD COMPARISON ===")

thresholds = [
    0.30,
    0.40,
    0.50,
    0.60,
    0.70
]

for threshold in thresholds:

    threshold_predictions = (
        probabilities >= threshold
    ).astype(int)

    precision = precision_score(
        y_test,
        threshold_predictions
    )

    recall = recall_score(
        y_test,
        threshold_predictions
    )

    f1 = f1_score(
        y_test,
        threshold_predictions
    )

    print(
        f"Threshold {threshold:.2f} | "
        f"Precision: {precision:.3f} | "
        f"Recall: {recall:.3f} | "
        f"F1: {f1:.3f}"
    )