from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.datasets import load_iris
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

NUMERIC = [
    "sepal_length",
    "sepal_width",
    "petal_length",
    "petal_width"
]

csv_path = Path(__file__).resolve().with_name("IRIS.csv")
if csv_path.is_file():
    df = pd.read_csv(csv_path)
else:
    iris = load_iris(as_frame=True)
    df = iris.data.rename(columns={
        "sepal length (cm)": "sepal_length",
        "sepal width (cm)": "sepal_width",
        "petal length (cm)": "petal_length",
        "petal width (cm)": "petal_width",
    })
    df["species"] = iris.target.map(dict(enumerate(iris.target_names)))
    print(f"{csv_path.name} not found; using scikit-learn's built-in Iris dataset.")

print("Shape:", df.shape)
print(df.dtypes)
print("Missing before cleaning:\n", df.isna().sum())
print("Duplicate rows:", df.duplicated().sum())

# Convert numeric columns
for col in NUMERIC:
    df[col] = pd.to_numeric(
        df[col].astype(str).str.strip().replace("", np.nan),
        errors="raise"
    )

print("Missing numeric values:", df[NUMERIC].isna().sum())

# Display species count
print("Species count:\n", df["species"].value_counts())


# Select four features. Species is the target.
X = df[NUMERIC]
y = df["species"]

# Remove rows with missing target labels
valid = y.notna()
X = X.loc[valid]
y = y.loc[valid]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

numeric = Pipeline([
    ("impute", SimpleImputer(strategy="median")),
    ("scale", StandardScaler()),
])

preprocess = ColumnTransformer([
    ("numeric", numeric, NUMERIC),
])

model = Pipeline([
    ("preprocess", preprocess),
    ("classifier", LogisticRegression(max_iter=1000)),
])

model.fit(X_train, y_train)

predicted = model.predict(X_test)

print(f"Train/test rows: {len(X_train)}/{len(X_test)}")

# Majority baseline accuracy
majority = np.repeat(y_train.mode().iloc[0], len(y_test))

print(f"Majority baseline accuracy: {accuracy_score(y_test, majority):.4f}")
print(f"Accuracy:  {accuracy_score(y_test, predicted):.4f}")
print(f"Precision: {precision_score(y_test, predicted, average='macro'):.4f}")
print(f"Recall:    {recall_score(y_test, predicted, average='macro'):.4f}")
print(f"F1:        {f1_score(y_test, predicted, average='macro'):.4f}")

print("Confusion matrix (actual rows, predicted columns):")
print(confusion_matrix(y_test, predicted, labels=model.classes_))


# Save model
joblib.dump(model, "iris-model.joblib")
print("Saved model: iris-model.joblib")

# Reload model
reloaded = joblib.load("iris-model.joblib")

# New sample prediction
payload = {
    "sepal_length": 5.1,
    "sepal_width": 3.5,
    "petal_length": 1.4,
    "petal_width": 0.2,
}

row = pd.DataFrame([payload])

prediction = reloaded.predict(row)[0]

probabilities = reloaded.predict_proba(row)[0]

print("Prediction:", prediction)

print("Species probabilities:")
for species, probability in zip(
    reloaded.classes_, probabilities
):
    print(species, ":", probability)


# Verify saving and reloading
np.testing.assert_array_equal(
    reloaded.predict(X_test), predicted
)

np.testing.assert_allclose(
    reloaded.predict_proba(X_test),
    model.predict_proba(X_test)
)

print("Model verification successful!")


# MLflow tracking
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("IRIS Classification")

with mlflow.start_run():

    mlflow.log_param("model", "logistic_regression")
    mlflow.log_param("split_seed", 42)

    mlflow.log_metrics({
        "accuracy": accuracy_score(y_test, predicted),
        "precision": precision_score(
            y_test, predicted, average="macro"
        ),
        "recall": recall_score(
            y_test, predicted, average="macro"
        ),
        "f1": f1_score(
            y_test, predicted, average="macro"
        ),
    })

    mlflow.log_artifact("iris-model.joblib")

print("MLflow tracking completed!")