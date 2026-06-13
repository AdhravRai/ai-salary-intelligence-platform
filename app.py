from flask import Flask,request,render_template
from src.pipelines.predict_pipeline import CustomData
from src.pipelines.predict_pipeline import PredictPipeline

application=Flask(__name__)

app=application


@app.route('/')
def home_page():
    return render_template('home.html')


@app.route('/predictdata',methods=['GET','POST'])
def predict_datapoint():

    if request.method=='GET':
        return render_template('index.html')

    else:
        data=CustomData(

            experience_level=request.form.get('experience_level'),

            employment_type=request.form.get('employment_type'),

            company_location=request.form.get('company_location'),

            company_size=request.form.get('company_size'),

            employee_residence=request.form.get('employee_residence'),

            education_required=request.form.get('education_required'),

            industry=request.form.get('industry'),

            years_experience=float(
                request.form.get('years_experience')
            ),

            remote_ratio=int(
                request.form.get('remote_ratio')
            ),

            job_description_length=int(
                request.form.get('job_description_length')
            ),

            benefits_score=float(
                request.form.get('benefits_score')
            )

        )

        pred_df=data.get_data_as_dataframe()

        predict_pipeline=PredictPipeline()

        results=predict_pipeline.predict(pred_df)

        return render_template(
            'home.html',
            results=round(results[0],2)
        )


if __name__=="__main__":
    app.run(host="0.0.0.0",debug=True,port=8080)