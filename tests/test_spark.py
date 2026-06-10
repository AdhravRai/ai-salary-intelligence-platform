# test_spark.py

from pyspark.sql import SparkSession

spark = SparkSession.builder \
    .appName("SalaryPrediction") \
    .getOrCreate()

data = [("Data Scientist", 1200000)]

df = spark.createDataFrame(data, ["role", "salary"])

df.show()

spark.stop()