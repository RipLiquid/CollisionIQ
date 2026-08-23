import joblib
import pandas as pd
import matplotlib.pyplot as plt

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
    confusion_matrix,
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    PrecisionRecallDisplay,
)


# -----------------------------------
# 1. Load cleaned dataset
# -----------------------------------

df = pd.read_csv(
    "data/processed/traffic_collisions_clean.csv"
)


# -----------------------------------
# 2. Remove N/R road-user records
#    for modeling only
# -----------------------------------

road_user_columns = [
    "AUTOMOBILE",
    "MOTORCYCLE",
    "PASSENGER",
    "BICYCLE",
    "PEDESTRIAN",
]

df = df[
    ~(df[road_user_columns] == "N/R").any(axis=1)
].copy()

print("Modeling records:", len(df))


# -----------------------------------
# 3. Create target
# -----------------------------------

df["TARGET"] = (
    df["INJURY_COLLISIONS"] == "YES"
).astype(int)


# -----------------------------------
# 4. Convert road-user fields
#    to binary variables
# -----------------------------------

df["AUTOMOBILE_INVOLVED"] = (
    df["AUTOMOBILE"] == "YES"
).astype(int)

df["MOTORCYCLE_INVOLVED"] = (
    df["MOTORCYCLE"] == "YES"
).astype(int)

df["PASSENGER_INVOLVED"] = (
    df["PASSENGER"] == "YES"
).astype(int)

df["BICYCLE_INVOLVED"] = (
    df["BICYCLE"] == "YES"
).astype(int)

df["PEDESTRIAN_INVOLVED"] = (
    df["PEDESTRIAN"] == "YES"
).astype(int)


# Treat each hour as its own category
df["HOUR_CATEGORY"] = (
    df["OCC_HOUR"].astype(str)
)


# -----------------------------------
# 5. Select features
# -----------------------------------

features = [
    "HOUR_CATEGORY",
    "OCC_MONTH",
    "OCC_DOW",
    "DIVISION",
    "NEIGHBOURHOOD_158",
    "AUTOMOBILE_INVOLVED",
    "MOTORCYCLE_INVOLVED",
    "PASSENGER_INVOLVED",
    "BICYCLE_INVOLVED",
    "PEDESTRIAN_INVOLVED",
]

X = df[features]
y = df["TARGET"]


# -----------------------------------
# 6. Train/test split
# -----------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y,
)


# -----------------------------------
# 7. Feature types
# -----------------------------------

numeric_features = [
    "AUTOMOBILE_INVOLVED",
    "MOTORCYCLE_INVOLVED",
    "PASSENGER_INVOLVED",
    "BICYCLE_INVOLVED",
    "PEDESTRIAN_INVOLVED",
]

categorical_features = [
    "HOUR_CATEGORY",
    "OCC_MONTH",
    "OCC_DOW",
    "DIVISION",
    "NEIGHBOURHOOD_158",
]


# -----------------------------------
# 8. Preprocessing
# -----------------------------------

preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            "passthrough",
            numeric_features,
        ),
        (
            "cat",
            OneHotEncoder(
                handle_unknown="ignore",
                drop="first",
            ),
            categorical_features,
        ),
    ]
)


# -----------------------------------
# 9. Logistic Regression
# -----------------------------------

model = Pipeline(
    steps=[
        (
            "preprocessor",
            preprocessor,
        ),
        (
            "classifier",
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                solver="saga",
            ),
        ),
    ]
)

print("Training final CollisionIQ model...")

model.fit(
    X_train,
    y_train,
)


# -----------------------------------
# 10. Save trained model
# -----------------------------------

model_path = "models/collisioniq_model.joblib"

joblib.dump(
    model,
    model_path,
)

print(f"Model saved to {model_path}")


# -----------------------------------
# 11. Predictions
# -----------------------------------

predictions = model.predict(
    X_test
)

probabilities = model.predict_proba(
    X_test
)[:, 1]


# -----------------------------------
# 12. Metrics
# -----------------------------------

accuracy = accuracy_score(
    y_test,
    predictions,
)

precision = precision_score(
    y_test,
    predictions,
)

recall = recall_score(
    y_test,
    predictions,
)

f1 = f1_score(
    y_test,
    predictions,
)

roc_auc = roc_auc_score(
    y_test,
    probabilities,
)

print("\n=== FINAL COLLISIONIQ MODEL ===")
print(f"Accuracy:  {accuracy:.3f}")
print(f"Precision: {precision:.3f}")
print(f"Recall:    {recall:.3f}")
print(f"F1 Score:  {f1:.3f}")
print(f"ROC-AUC:   {roc_auc:.3f}")


matrix = confusion_matrix(
    y_test,
    predictions,
)

print("\n=== CONFUSION MATRIX ===")
print(matrix)


# -----------------------------------
# 13. Confusion Matrix
# -----------------------------------

ConfusionMatrixDisplay(
    confusion_matrix=matrix,
    display_labels=[
        "Non-Injury",
        "Injury",
    ],
).plot()

plt.title(
    "CollisionIQ Confusion Matrix"
)

plt.tight_layout()

plt.savefig(
    "images/confusion_matrix.png",
    dpi=300,
)

plt.show()


# -----------------------------------
# 14. ROC Curve
# -----------------------------------

RocCurveDisplay.from_predictions(
    y_test,
    probabilities,
)

plt.title(
    "CollisionIQ ROC Curve"
)

plt.tight_layout()

plt.savefig(
    "images/roc_curve.png",
    dpi=300,
)

plt.show()


# -----------------------------------
# 15. Precision-Recall Curve
# -----------------------------------

PrecisionRecallDisplay.from_predictions(
    y_test,
    probabilities,
)

plt.title(
    "CollisionIQ Precision-Recall Curve"
)

plt.tight_layout()

plt.savefig(
    "images/precision_recall_curve.png",
    dpi=300,
)

plt.show()