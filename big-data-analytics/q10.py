from pyspark.sql import SparkSession
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.regression import LinearRegression

# Initialize Spark Session
spark = SparkSession.builder \
    .appName("Linear Regression CSV") \
    .getOrCreate()

# Load CSV Data

df = spark.read.csv("file:///home/grayscaledev/Developer/uni/big-data-lab/salary_data.csv", header=True, inferSchema=True)

# Convert to Features Vector

assembler = VectorAssembler(
    inputCols=["experience"], 
    outputCol="features"
)

data = assembler.transform(df)

# Select required columns
final_data = data.select("features", "salary")

# Rename salary → label (required by Spark ML)
final_data = final_data.withColumnRenamed("salary", "label")

# Train Model

lr = LinearRegression(featuresCol="features", labelCol="label")
model = lr.fit(final_data)

# Model Info

print("Coefficient:", model.coefficients)
print("Intercept:", model.intercept)

# Predictions

predictions = model.transform(final_data)

print("Predictions:")
predictions.select("features", "label", "prediction").show()

# Stop Spark

spark.stop()
