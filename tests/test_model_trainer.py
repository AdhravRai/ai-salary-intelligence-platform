import tempfile
import unittest
from pathlib import Path
from unittest import mock

import mlflow
import numpy as np
from sklearn.dummy import DummyRegressor

from src.components.model_trainer import ModelTrainer
from src.utils.utils import (
    calculate_regression_metrics,
    evaluate_models,
    load_object,
)


class RegressionMetricsTests(unittest.TestCase):
    def test_evaluate_models_calculates_validation_metrics(self):
        X_train = np.array([[0.0], [1.0], [2.0]])
        y_train = np.array([0.0, 1.0, 2.0])
        X_validation = np.array([[3.0], [4.0]])
        y_validation = np.array([2.0, 3.0])

        report = evaluate_models(
            X_train=X_train,
            y_train=y_train,
            X_validation=X_validation,
            y_validation=y_validation,
            models={"Mean": DummyRegressor(strategy="mean")},
        )

        self.assertAlmostEqual(report["Mean"]["mae"], 1.5)
        self.assertAlmostEqual(report["Mean"]["rmse"], np.sqrt(2.5))
        self.assertAlmostEqual(report["Mean"]["r2"], -9.0)

    def test_calculate_regression_metrics_returns_expected_values(self):
        metrics = calculate_regression_metrics(
            y_true=np.array([1.0, 2.0, 3.0]),
            y_pred=np.array([1.0, 2.0, 4.0]),
        )

        self.assertAlmostEqual(metrics["mae"], 1.0 / 3.0)
        self.assertAlmostEqual(metrics["rmse"], np.sqrt(1.0 / 3.0))
        self.assertAlmostEqual(metrics["r2"], 0.5)


class ModelTrainerTests(unittest.TestCase):
    def test_selection_uses_validation_and_saves_final_fitted_model(self):
        train_features = np.column_stack(
            (np.linspace(-2.0, 2.0, 100), np.arange(100, dtype=float))
        )
        train_targets = 3.0 * train_features[:, 0] + 0.2 * train_features[:, 1]
        train_arr = np.column_stack((train_features, train_targets))

        test_features = np.column_stack(
            (np.arange(1000.0, 1020.0), np.arange(2000.0, 2020.0))
        )
        test_targets = 2.0 * test_features[:, 0] - test_features[:, 1]
        test_arr = np.column_stack((test_features, test_targets))

        evaluation_calls = []
        real_evaluate_models = evaluate_models

        def record_evaluation(**kwargs):
            evaluation_calls.append(kwargs)
            return real_evaluate_models(**kwargs)

        with tempfile.TemporaryDirectory() as temp_dir:
            trainer = ModelTrainer()
            trainer.model_trainer_config.trained_model_file_path = str(
                Path(temp_dir) / "model.pkl"
            )
            mlflow_patcher = mock.patch("src.components.model_trainer.mlflow")
            mlflow_mock = mlflow_patcher.start()
            self.addCleanup(mlflow_patcher.stop)
            mlflow_mock.models.infer_signature.side_effect = (
                mlflow.models.infer_signature
            )

            with mock.patch(
                "src.components.model_trainer.evaluate_models",
                side_effect=record_evaluation,
            ):
                test_r2 = trainer.initiate_model_trainer(train_arr, test_arr)

            self.assertEqual(len(evaluation_calls), 5)
            for evaluation in evaluation_calls:
                self.assertEqual(evaluation["X_train"].shape[0], 80)
                self.assertEqual(evaluation["X_validation"].shape[0], 20)
                self.assertLess(np.max(evaluation["X_train"]), 1000.0)
                self.assertLess(np.max(evaluation["X_validation"]), 1000.0)

            self.assertEqual(
                mlflow_mock.set_experiment.call_args.args[0],
                "AI_Salary_Intelligence",
            )
            self.assertEqual(mlflow_mock.start_run.call_count, 6)
            run_names = [
                call.kwargs["run_name"]
                for call in mlflow_mock.start_run.call_args_list
            ]
            self.assertEqual(
                run_names[:5],
                [
                    "Candidate - Linear Regression",
                    "Candidate - Random Forest",
                    "Candidate - Gradient Boosting",
                    "Candidate - Extra Trees",
                    "Candidate - KNN",
                ],
            )
            self.assertTrue(run_names[5].startswith("Final Evaluation - "))

            self.assertEqual(mlflow_mock.log_params.call_count, 6)
            candidate_params = [
                call.args[0] for call in mlflow_mock.log_params.call_args_list[:5]
            ]
            self.assertTrue(
                all("model_name" in params for params in candidate_params)
            )
            self.assertEqual(candidate_params[-1]["n_neighbors"], 20)

            logged_metrics = [
                call.args[0] for call in mlflow_mock.log_metrics.call_args_list
            ]
            self.assertEqual(len(logged_metrics), 6)
            for metrics in logged_metrics[:5]:
                self.assertEqual(
                    set(metrics),
                    {"validation_r2", "validation_mae", "validation_rmse"},
                )
            best_candidate = max(
                range(5),
                key=lambda index: logged_metrics[index]["validation_r2"],
            )
            selected_candidate_name = run_names[best_candidate].removeprefix(
                "Candidate - "
            )
            self.assertEqual(
                run_names[5],
                f"Final Evaluation - {selected_candidate_name}",
            )
            self.assertEqual(
                set(logged_metrics[-1]),
                {"test_r2", "test_mae", "test_rmse"},
            )
            self.assertEqual(
                mlflow_mock.log_params.call_args_list[-1].args[0][
                    "training_sample_count"
                ],
                100,
            )
            self.assertEqual(
                mlflow_mock.log_params.call_args_list[-1].args[0][
                    "test_sample_count"
                ],
                20,
            )
            self.assertEqual(
                mlflow_mock.log_params.call_args_list[-1].args[0]["feature_count"],
                2,
            )

            mlflow_mock.sklearn.log_model.assert_called_once()
            log_model_kwargs = mlflow_mock.sklearn.log_model.call_args.kwargs
            saved_model = load_object(trainer.model_trainer_config.trained_model_file_path)
            logged_model = log_model_kwargs["sk_model"]
            np.testing.assert_allclose(
                saved_model.predict(test_features),
                logged_model.predict(test_features),
            )
            self.assertEqual(log_model_kwargs["input_example"].shape, (5, 2))
            self.assertIsNotNone(log_model_kwargs["signature"].inputs)
            expected_test_metrics = calculate_regression_metrics(
                test_targets,
                saved_model.predict(test_features),
            )
            self.assertAlmostEqual(
                test_r2,
                expected_test_metrics["r2"],
            )
            self.assertAlmostEqual(
                logged_metrics[-1]["test_mae"],
                expected_test_metrics["mae"],
            )
            self.assertAlmostEqual(
                logged_metrics[-1]["test_rmse"],
                expected_test_metrics["rmse"],
            )


if __name__ == "__main__":
    unittest.main()
