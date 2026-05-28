from pyspark import SparkContext

# Initialize Spark Context
sc = SparkContext("local[*]", "Transformations and Actions")

# Create RDD from a list
data = [1, 2, 3, 4, 5, 6, 7, 8, 9]

rdd = sc.parallelize(data)

# Transformations

# 1. Map: Square each number
mapped_rdd = rdd.map(lambda x: x * x)

# 2. Filter: Keep even numbers
filtered_rdd = mapped_rdd.filter(lambda x: x % 2 == 0)

# 3. FlatMap: Split words into characters
text_rdd = sc.parallelize(["big data", "spark rdd"])
flatmapped_rdd = text_rdd.flatMap(lambda x: x.split(" "))

# Actions

# Collect results
print("Mapped (Squares):", mapped_rdd.collect())

print("Filtered (Even Squares):", filtered_rdd.collect())

print("FlatMapped (Words):", flatmapped_rdd.collect())

# Count elements
print("Count:", rdd.count())

# First element
print("First Element:", rdd.first())

# Reduce (sum of elements)
sum_result = rdd.reduce(lambda a, b: a + b)
print("Sum:", sum_result)

# Stop Spark Context
sc.stop()
