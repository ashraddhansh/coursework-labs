from pyspark.sql import SparkSession
from pyspark.ml.feature import Tokenizer, StopWordsRemover, HashingTF, IDF, StringIndexer
from pyspark.sql.functions import split
from pyspark.ml.classification import NaiveBayes
from pyspark.ml.evaluation import MulticlassClassificationEvaluator

# Initialize Spark
spark = SparkSession.builder \
    .appName("Spam Classification") \
    .getOrCreate()

# Load Dataset
df = spark.read.text("file:///home/grayscaledev/Developer/uni/big-data-lab/spamhamdata.csv")

# Split into label and text (tab-separated)
df = df.withColumn("parts", split(df["value"], "\t"))

df = df.selectExpr(
    "parts[0] as label",
    "parts[1] as text"
)


# Convert Label (ham/spam to 0/1)
indexer = StringIndexer(inputCol="label", outputCol="labelIndex")
df = indexer.fit(df).transform(df)

# Text Preprocessing

# Tokenization
tokenizer = Tokenizer(inputCol="text", outputCol="words")
words_data = tokenizer.transform(df)

# Stopword Removal
remover = StopWordsRemover(inputCol="words", outputCol="filtered")
filtered_data = remover.transform(words_data)

# TF
hashingTF = HashingTF(inputCol="filtered", outputCol="rawFeatures", numFeatures=50)
tf_data = hashingTF.transform(filtered_data)

# IDF
idf = IDF(inputCol="rawFeatures", outputCol="features")
idf_model = idf.fit(tf_data)
final_data = idf_model.transform(tf_data)

# Train-Test Split
train_data, test_data = final_data.randomSplit([0.7, 0.3])

# Train Naïve Bayes Model
nb = NaiveBayes(featuresCol="features", labelCol="labelIndex")
model = nb.fit(train_data)

# Predictions
predictions = model.transform(test_data)

print("Predictions:")
predictions.select("text", "label", "prediction").show(truncate=False)

# Evaluation
evaluator = MulticlassClassificationEvaluator(
    labelCol="labelIndex",
    predictionCol="prediction",
    metricName="accuracy"
)

accuracy = evaluator.evaluate(predictions)

print("Accuracy:", accuracy)

spark.stop()
