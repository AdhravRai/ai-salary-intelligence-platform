import os
import sys
from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from src.exceptions import CustomException
from src.logger import logging

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from src.utils.utils import save_object

@dataclass
class DataTransformationConfig:
    preprocessor_obj_file_path=os.path.join("artifacts","preprocessor.pkl")
class DataTransformation:
    def __init__(self):
        self.data_transformation_config=DataTransformationConfig()
    def get_data_transformer_object(self):
        try:
            num_cols=[
                "years_experience",
                "remote_ratio",
                "job_description_length",
                "benefits_score"
            ]
            cat_cols = [
                "experience_level",
                "employment_type",
                "company_location",
                "company_size",
                "employee_residence",
                "education_required",
                "industry"
            ]
            num_pipeline=Pipeline(
                steps=[
                    ("imputer",SimpleImputer(strategy="median")),
                    ("scaler",StandardScaler())
                ]
            )
            cat_pipeline=Pipeline(
                steps=[
                    ("imputer",SimpleImputer(strategy="most_frequent")),
                    ("one_hot_encoder",OneHotEncoder(handle_unknown="ignore",sparse_output=False))
                ]
            )
            preprocessor=ColumnTransformer(
                [
                    ("num_pipeline",num_pipeline,num_cols),
                    ("cat_pipeline",cat_pipeline,cat_cols)
                ]
            )
            logging.info("preprocessing completed")
            return preprocessor
        except Exception as e:
            raise CustomException(e,sys)
        
    def initiate_data_transformation(self,train_data_path,test_data_path):
        try:
            train_df=pd.read_csv(train_data_path)
            test_df=pd.read_csv(test_data_path)
            logging.info("train and  test data loaded successfully")

            preprocessing_obj=(self.get_data_transformer_object())
            target_column="salary_usd"
            cols_to_drop=[
                "job_id",
                "company_name",
                "posting_date",
                "application_deadline",
                "salary_currency",
                "required_skills"
            ]
            input_feature_train_df=(
                train_df.drop(columns=[target_column]+cols_to_drop,axis=1)
            )
            target_feature_train_df=(train_df[target_column])
            input_feature_test_df=(test_df.drop(columns=[target_column]+cols_to_drop,axis=1))
            target_feature_test_df=(test_df[target_column])

            logging.info("Applying preprocessing object")
            input_feature_train_arr=(preprocessing_obj.fit_transform(input_feature_train_df))
            input_feature_test_arr=(preprocessing_obj.transform(input_feature_test_df))
            
            print("Train Input Shape:", input_feature_train_arr.shape)
            print("Train Target Shape:", np.array(target_feature_train_df).shape)

            print(type(input_feature_train_arr))
            train_arr = np.c_[
                input_feature_train_arr,
                np.array(target_feature_train_df)
            ]
            test_arr = np.c_[
                input_feature_test_arr,
                np.array(target_feature_test_df)
            ]
            save_object(
                file_path=self.data_transformation_config.preprocessor_obj_file_path,
                obj=preprocessing_obj
            )
            logging.info("Preprocessor Object Saved")
            return (
                train_arr,
                test_arr,
                self.data_transformation_config.preprocessor_obj_file_path
            )

        except Exception as e:
            raise CustomException(e, sys)







