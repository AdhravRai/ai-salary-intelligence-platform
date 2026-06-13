import mlflow
from sklearn.datasets import make_regression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

X, y = make_regression(
    n_samples=1000,
    n_features=10,
    noise=20,
    random_state=42
)

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

mlflow.set_experiment("salary_prediction")

with mlflow.start_run():

    model = RandomForestRegressor(
        n_estimators=100,
        random_state=42
    )

    model.fit(X_train, y_train)

    preds = model.predict(X_test)

    r2 = r2_score(y_test, preds)

    mlflow.log_param("n_estimators", 100)
    mlflow.log_metric("r2_score", r2)

    print(f"R2 Score: {r2}")