import os
import pickle
import yaml
import pandas as pd
from urllib.parse import urlparse

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

import mlflow
from mlflow.models import infer_signature

# ---- DagsHub MLflow credentials ----
os.environ['MLFLOW_TRACKING_URI'] = "https://dagshub.com/hamideh.shahrabi/MachineLearningPipeline.mlflow"
os.environ['MLFLOW_TRACKING_USERNAME'] = "hamideh.shahrabi"
os.environ["MLFLOW_TRACKING_PASSWORD"] = "a08b8746481c8be566ce82622ac6d89301e3a4f1"


def hyperparameter_tuning(X_train, y_train, param_grid):
    rf = RandomForestClassifier()
    grid_search = GridSearchCV(
        estimator=rf,
        param_grid=param_grid,
        cv=3,
        n_jobs=-1,
        verbose=2
    )
    grid_search.fit(X_train, y_train)
    return grid_search


# Load params
params = yaml.safe_load(open("params.yaml"))["train"]


def train(data_path, model_path, random_state, n_estimators, max_depth):
    # Load data
    data = pd.read_csv(data_path)
    X = data.drop(columns=["Outcome"])
    y = data["Outcome"]

    # Optional: cast to float to avoid integer/missing-value schema warnings
    # X = X.astype("float64")

    mlflow.set_tracking_uri(os.environ['MLFLOW_TRACKING_URI'])

    with mlflow.start_run():
        # Train/test split (use provided random_state)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.20, random_state=random_state
        )
        # (Signature not strictly needed since we aren't using log_model, but harmless)
        signature = infer_signature(X_train, y_train)

        # Hyperparameter grid (you can still use values from params if you want)
        param_grid = {
            "n_estimators": [100, 200],
            "max_depth": [5, 10, None],
            "min_samples_split": [2, 5],
            "min_samples_leaf": [1, 2],
        }

        # Grid search
        grid_search = hyperparameter_tuning(X_train, y_train, param_grid)
        best_model = grid_search.best_estimator_

        # Evaluate
        y_pred = best_model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        print(f"Accuracy:{accuracy}")

        # Log metrics & params
        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_param("best_n_estimators", grid_search.best_params_["n_estimators"])
        mlflow.log_param("best_max_depth", grid_search.best_params_["max_depth"])
        mlflow.log_param("best_min_samples_split", grid_search.best_params_["min_samples_split"])
        mlflow.log_param("best_min_samples_leaf", grid_search.best_params_["min_samples_leaf"])

        # Log evaluation artifacts
        cm = confusion_matrix(y_test, y_pred)
        cr = classification_report(y_test, y_pred)
        mlflow.log_text(str(cm), "confusion_matrix.txt")
        mlflow.log_text(cr, "classification_report.txt")

        # Save model locally
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        pickle.dump(best_model, open(model_path, "wb"))
        print(f"Model saved to {model_path}")

        # ALSO log the model file to MLflow so it shows up in DagsHub artifacts
        mlflow.log_artifact(model_path, artifact_path="model")


if __name__ == "__main__":
    train(
        params["data"],
        params["model"],
        params["random_state"],
        params["n_estimators"],
        params["max_depth"],
    )