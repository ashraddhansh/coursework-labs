from pyspark.sql import SparkSession
from pyspark.ml.feature import VectorAssembler, StringIndexer
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.evaluation import MulticlassClassificationEvaluator

# Initialize Spark
spark = SparkSession.builder \
    .appName("Random Forest Classification") \
    .getOrCreate()

# Load Dataset
df = spark.read.csv("file:///home/grayscaledev/Developer/uni/big-data-lab/titanic.csv", header=True, inferSchema=True)
# Preprocessing
# Convert categorical column
sex_indexer = StringIndexer(inputCol="Sex", outputCol="SexIndex")
df = sex_indexer.fit(df).transform(df)

# Handle missing values
df = df.fillna({
    "Age": 0,
    "Fare": 0
})
# Feature Engineering
assembler = VectorAssembler(
    inputCols=["Pclass", "SexIndex", "Age", "Fare"],
    outputCol="features"
)

data = assembler.transform(df)

final_data = data.select("features", "Survived")
final_data = final_data.withColumnRenamed("Survived", "label")

# Train-Test Split
train_data, test_data = final_data.randomSplit([0.7, 0.3])

# Train Random Forest Model
rf = RandomForestClassifier(
    featuresCol="features",
    labelCol="label",
    numTrees=10   # number of trees
)

model = rf.fit(train_data)

# Predictions
predictions = model.transform(test_data)

print("Predictions:")
predictions.select("features", "label", "prediction").show()

# Evaluation
evaluator = MulticlassClassificationEvaluator(
    labelCol="label",
    predictionCol="prediction",
    metricName="accuracy"
)

accuracy = evaluator.evaluate(predictions)

print("Accuracy:", accuracy)

# Feature Importance (VERY IMPORTANT)
print("Feature Importances:", model.featureImportances)

spark.stop()
