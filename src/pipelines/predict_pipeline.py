import sys
import pandas as pd 
from src.exceptions import CustomException
from src.logger import logging
from src.utils.utils import load_object

class PredictPipeline:
    def __init__(self):
        pass
    def predict(self,features):
        try:
            logging.info("Loading model and Preprocessor")
            model_path="artifacts/model.pkl"
            preprocessor_path="artifacts/preprocessor.pkl"
            model=load_object(model_path)
            preprocessor=load_object(preprocessor_path)
            logging.info("Transforming Input data")
            data_scaled=preprocessor.transform(features)
            logging.info("mMaking Prediction")

            predictions=model.predict(data_scaled)
            return predictions
        except Exception as e:
            raise CustomException(e,sys)
class CustomData:
    def __init__(
        self,
        experience_level,
        employment_type,
        company_location,
        company_size,
        employee_residence,
        education_required,
        industry,
        years_experience,
        remote_ratio,
        job_description_length,
        benefits_score
    ):
        self.experience_level = experience_level
        self.employment_type = employment_type
        self.company_location = company_location
        self.company_size = company_size
        self.employee_residence = employee_residence
        self.education_required = education_required
        self.industry = industry

        self.years_experience = years_experience
        self.remote_ratio = remote_ratio
        self.job_description_length = job_description_length
        self.benefits_score = benefits_score
    def get_data_as_dataframe(self):
        try:
            custom_data_inputdict={ "experience_level": [self.experience_level],
                "employment_type":[self.employment_type],
                "company_location" :[self.company_location],
                "company_size": [self.company_size],
                "employee_residence": [ self.employee_residence],
                "education_required" :[self.education_required],
                "industry":[self.industry],
                "years_experience": [self.years_experience],
                "remote_ratio":[self.remote_ratio],
                "job_description_length":[self.job_description_length ],
                "benefits_score" :[self.benefits_score]}
            df=pd.DataFrame(custom_data_inputdict)
            logging.info("Input DataFrame Created")
            return df

        except Exception as e:
            raise CustomException(e,sys)

