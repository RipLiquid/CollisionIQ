import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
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
# 3. Select features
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
# 4. Train/test split
# -----------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# -----------------------------------
# 5. Feature types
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
# 6. Preprocessor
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
# 7. Models
# -----------------------------------

models = {

    "Logistic Regression":
        LogisticRegression(
            max_iter=500,
            class_weight="balanced",
            solver="saga"
        ),

    "Random Forest":
        RandomForestClassifier(
            n_estimators=100,
            max_depth=15,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        )
}


# -----------------------------------
# 8. Train and compare
# -----------------------------------

for name, classifier in models.items():

    print(f"\nTraining {name}...")


    model = Pipeline(
        steps=[
            (
                "preprocessor",
                preprocessor
            ),
            (
                "classifier",
                classifier
            )
        ]
    )


    model.fit(
        X_train,
        y_train
    )


    predictions = model.predict(
        X_test
    )

    probabilities = model.predict_proba(
        X_test
    )[:, 1]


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


    print(f"\n{name}")

    print(f"Accuracy:  {accuracy:.3f}")
    print(f"Precision: {precision:.3f}")
    print(f"Recall:    {recall:.3f}")
    print(f"F1 Score:  {f1:.3f}")
    print(f"ROC-AUC:   {roc_auc:.3f}")