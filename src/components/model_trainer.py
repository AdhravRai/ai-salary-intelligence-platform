import os
import sys
from dataclasses import dataclass

import mlflow
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor

from src.exceptions import CustomException
from src.logger import logging
from src.utils.utils import (
    calculate_regression_metrics,
    evaluate_models,
    save_object,
)


@dataclass
class ModelTrainerConfig:
    trained_model_file_path: str = os.path.join("artifacts", "model.pkl")
    experiment_name: str = "AI_Salary_Intelligence"
    validation_size: float = 0.2
    random_state: int = 42


class ModelTrainer:
    def __init__(self):
        self.model_trainer_config = ModelTrainerConfig()

    def initiate_model_trainer(self, train_arr, test_arr):
        try:
            logging.info("Splitting training data into training and validation sets")
            X_train = train_arr[:, :-1]
            y_train = train_arr[:, -1]
            X_test = test_arr[:, :-1]
            y_test = test_arr[:, -1]

            X_fit, X_validation, y_fit, y_validation = train_test_split(
                X_train,
                y_train,
                test_size=self.model_trainer_config.validation_size,
                random_state=self.model_trainer_config.random_state,
            )

            models = {
                "Linear Regression": LinearRegression(),
                "Random Forest": RandomForestRegressor(
                    n_estimators=200,
                    min_samples_split=2,
                    max_features="sqrt",
                    max_depth=None,
                    random_state=self.model_trainer_config.random_state,
                ),
                "Gradient Boosting": GradientBoostingRegressor(
                    random_state=self.model_trainer_config.random_state
                ),
                "Extra Trees": ExtraTreesRegressor(
                    random_state=self.model_trainer_config.random_state
                ),
                "KNN": KNeighborsRegressor(n_neighbors=20),
            }

            mlflow.set_experiment(self.model_trainer_config.experiment_name)
            validation_report = {}
            for model_name, model in models.items():
                with mlflow.start_run(run_name=f"Candidate - {model_name}"):
                    model_metrics = evaluate_models(
                        X_train=X_fit,
                        y_train=y_fit,
                        X_validation=X_validation,
                        y_validation=y_validation,
                        models={model_name: model},
                    )[model_name]
                    validation_report[model_name] = model_metrics

                    mlflow.set_tag("run_type", "candidate_evaluation")
                    mlflow.log_params(
                        {
                            "model_name": model_name,
                            **model.get_params(deep=False),
                        }
                    )
                    mlflow.log_metrics(
                        {
                            "validation_r2": model_metrics["r2"],
                            "validation_mae": model_metrics["mae"],
                            "validation_rmse": model_metrics["rmse"],
                        }
                    )

            best_model_name = max(
                validation_report,
                key=lambda name: validation_report[name]["r2"],
            )
            best_model = models[best_model_name]
            logging.info("Best model selected by validation R2: %s", best_model_name)
            logging.info(
                "Best validation R2: %s",
                validation_report[best_model_name]["r2"],
            )

            logging.info("Retraining selected model on the complete training dataset")
            best_model.fit(X_train, y_train)
            test_predictions = best_model.predict(X_test)
            test_metrics = calculate_regression_metrics(y_test, test_predictions)

            save_object(
                file_path=self.model_trainer_config.trained_model_file_path,
                obj=best_model,
            )

            input_example = X_train[: min(len(X_train), 5)]
            signature = mlflow.models.infer_signature(
                input_example,
                best_model.predict(input_example),
            )
            with mlflow.start_run(
                run_name=f"Final Evaluation - {best_model_name}"
            ):
                mlflow.set_tag("run_type", "final_model_evaluation")
                mlflow.set_tag("model_name", best_model_name)
                mlflow.log_params(
                    {
                        "model_name": best_model_name,
                        **best_model.get_params(deep=False),
                        "training_sample_count": len(y_train),
                        "test_sample_count": len(y_test),
                        "feature_count": X_train.shape[1],
                    }
                )
                mlflow.log_metrics(
                    {
                        "test_r2": test_metrics["r2"],
                        "test_mae": test_metrics["mae"],
                        "test_rmse": test_metrics["rmse"],
                    }
                )
                mlflow.sklearn.log_model(
                    sk_model=best_model,
                    name="final_model",
                    signature=signature,
                    input_example=input_example,
                    metadata={
                        "model_name": best_model_name,
                        "selection_metric": "validation_r2",
                    },
                )

            return test_metrics["r2"]

        except Exception as e:
            logging.exception("Model training or MLflow tracking failed")
            raise CustomException(e, sys) from e
