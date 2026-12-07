import os
import pickle

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def save_object(file_path, obj):
    dir_path = os.path.dirname(file_path)
    os.makedirs(dir_path, exist_ok=True)

    with open(file_path, "wb") as file_obj:
        pickle.dump(obj, file_obj)


def load_object(file_path):
    with open(file_path, "rb") as file_obj:
        return pickle.load(file_obj)


def calculate_regression_metrics(y_true, y_pred):
    return {
        "r2": r2_score(y_true, y_pred),
        "mae": mean_absolute_error(y_true, y_pred),
        "rmse": mean_squared_error(y_true, y_pred) ** 0.5,
    }


def evaluate_models(X_train, y_train, X_validation, y_validation, models):
    report = {}

    for model_name, model in models.items():
        model.fit(X_train, y_train)
        validation_predictions = model.predict(X_validation)
        report[model_name] = calculate_regression_metrics(
            y_validation,
            validation_predictions,
        )

    return report
