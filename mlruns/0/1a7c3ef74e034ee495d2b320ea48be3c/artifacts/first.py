import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import dagshub

# Load the Iris dataset
iris = load_iris()
X = iris.data
y= iris.target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestClassifier(n_estimators=100, random_state=42)
with mlflow.start_run(run_name="RandomForest_Iris"):
    

    model.fit(X_train, y_train)

    mlflow.sklearn.log_model(model, "model")
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    mlflow.log_metric("accuracy", accuracy)

    print(f"Accuracy: {accuracy}")
    print("Classification Report:")
    print(classification_report(y_test, y_pred))

    mlflow.log_artifact(__file__)  # Log the current script as an artifact
    mlflow.set_tag("model_type", "RandomForest")
    mlflow.set_tag("dataset", "Iris")

