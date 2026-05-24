import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import joblib

# Start MLflow Tracking
mlflow.set_experiment("Iris_Classification_Project")

with mlflow.start_run():
    # 1. Load data
    iris = load_iris()
    X_train, X_test, y_train, y_test = train_test_split(iris.data, iris.target, test_size=0.2)

    # 2. Train model
    model = RandomForestClassifier(n_estimators=100)
    model.fit(X_train, y_train)

    # 3. Log metrics to MLflow
    accuracy = model.score(X_test, y_test)
    mlflow.log_metric("accuracy", accuracy)
    print(f"Logged Accuracy: {accuracy}")

    # 4. Register the model in MLflow Model Registry
    mlflow.sklearn.log_model(model, "iris_model", registered_model_name="IrisModelV1")
    print("Model registered in MLflow Registry!")