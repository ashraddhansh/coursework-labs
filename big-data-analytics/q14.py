from pyspark.sql import SparkSession
from pyspark.ml.feature import Tokenizer, StopWordsRemover, HashingTF, IDF

# Initialize Spark
spark = SparkSession.builder \
    .appName("TF-IDF Example") \
    .getOrCreate()

# Sample Text Data
data = [
    (0, "big data is powerful"),
    (1, "spark makes big data fast"),
    (2, "data science is interesting")
]

df = spark.createDataFrame(data, ["id", "text"])

# Step 1: Tokenization
tokenizer = Tokenizer(inputCol="text", outputCol="words")
words_data = tokenizer.transform(df)

# Step 2: Stopword Removal
remover = StopWordsRemover(inputCol="words", outputCol="filtered")
filtered_data = remover.transform(words_data)

# Step 3: Term Frequency (TF)
hashingTF = HashingTF(inputCol="filtered", outputCol="rawFeatures", numFeatures=20)
featurized_data = hashingTF.transform(filtered_data)

# Step 4: IDF
idf = IDF(inputCol="rawFeatures", outputCol="features")
idf_model = idf.fit(featurized_data)

rescaled_data = idf_model.transform(featurized_data)

# Output
print("TF-IDF Features:")
rescaled_data.select("id", "features").show(truncate=False)

spark.stop()
