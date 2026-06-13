import os
import sys
from dataclasses import dataclass
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor,GradientBoostingRegressor,ExtraTreesRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import r2_score
from src.exceptions import CustomException

from src.logger import logging
from src.utils.utils import save_object

from src.utils.utils import evaluate_models
import mlflow

@dataclass
class ModelTrainerConfig:
    trained_model_file_path=os.path.join("artifacts","model.pkl")
class ModelTrainer:
    def __init__(self):
        self.model_trainer_config=(ModelTrainerConfig())
    def initiate_model_trainer(self,train_arr,test_arr):
        try:
            logging.info("Splitting training and testing arrays")
            X_train=train_arr[:,:-1]
            X_test=test_arr[:,:-1]
            y_train=train_arr[:,-1]
            y_test=test_arr[:,-1]
            models={
                "Linear Regression":LinearRegression(),
                "Random Forest":RandomForestRegressor(n_estimators=200,min_samples_split=2,max_features='sqrt',max_depth=None,random_state=42),
                "Gradient Boosting":GradientBoostingRegressor(random_state=42),
                "Extra Tress":ExtraTreesRegressor(random_state=42),
                "KNN":KNeighborsRegressor(n_neighbors=20)
            }
            model_report=evaluate_models(
                X_train=X_train,
                X_test=X_test,
                y_train=y_train,
                y_test=y_test,
                models=models
            )
            best_model_score = max(sorted(model_report.values()))              
            best_model_name = list(
                model_report.keys()
            )[
                list(model_report.values()).index(
                    best_model_score
                )
            ]
            best_model = models[best_model_name]
            logging.info(f"Best Model Found : {best_model_name}")
            logging.info(
                f"Best Model Score : {best_model_score}"
            )
            mlflow.set_experiment("AI_Salary_Intelligence")
            with mlflow.start_run():
                predicted = best_model.predict(X_test)
                r2_square = r2_score(y_test,predicted)
                for model_name, score in model_report.items():
                  mlflow.log_metric(
                      model_name.replace(" ", "_"),
                      score
                  )
                mlflow.log_param(
                    "model_name",
                    best_model_name
                )           
                mlflow.log_metric(
                    "r2_score",
                    r2_square
                    )
                mlflow.sklearn.log_model(
                    best_model,
                    artifact_path="model"
                )

            save_object(
                file_path=self.model_trainer_config.trained_model_file_path,
                obj=best_model
            )
            return r2_square

        except Exception as e:
            raise CustomException(e,sys)