import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import dagshub
import os

# Load the Iris dataset
iris = load_iris()
X = iris.data
y = iris.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

params = {
    'max_depth': [5, 10, 15],
    'n_estimators': [2, 3, 4, 5]
}

# Init DagsHub MLflow
dagshub.init()

mlflow.set_experiment('MLFLOW-1')
mlflow.autolog()  # Enable autologging for sklearn
with mlflow.start_run():

    rf = RandomForestClassifier(random_state=42)
    grid = GridSearchCV(estimator=rf, param_grid=params, cv=5)
    grid.fit(X_train, y_train)

    best_model = grid.best_estimator_
    best_params = grid.best_params_

    y_pred = best_model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)




    # Log code file safely
    try:
        mlflow.log_artifact(__file__)
    except:
        print("Running in notebook, __file__ not available")

    print("Best Params:", best_params)
    print("Accuracy:", accuracy)