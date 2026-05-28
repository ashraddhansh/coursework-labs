from pyspark.sql import SparkSession

# Initialize Spark Session
spark = SparkSession.builder \
    .appName("Temporary Tables Example") \
    .getOrCreate()

# Create DataFrame

data = [
    (1, "Alice", 25),
    (2, "Bob", 30),
    (3, "Charlie", 35),
    (4, "David", 28),
    (5, "Eve", 40)
]

columns = ["id", "name", "age"]

df = spark.createDataFrame(data, columns)

# Create Temporary View

df.createOrReplaceTempView("people")

# Viewing Data

print("Full Table:")
spark.sql("SELECT * FROM people").show()

# Querying Temporary Table

# Filter query
print("Age > 30:")
spark.sql("SELECT * FROM people WHERE age > 30").show()

# Aggregation query
print("Average Age:")
spark.sql("SELECT AVG(age) AS avg_age FROM people").show()

# Group By query
print("Group By Age:")
spark.sql("SELECT age, COUNT(*) FROM people GROUP BY age").show()

# Stop Spark Session

spark.stop()
