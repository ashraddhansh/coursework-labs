from pyspark import SparkContext

# Initialize Spark Context
sc = SparkContext("local[*]", "Key-Value RDD Example")

data = [
    ("apple", 2),
    ("banana", 3),
    ("apple", 4),
    ("banana", 1),
    ("orange", 5)
]

# Create Key-Value RDD
rdd = sc.parallelize(data)

# Key-Value Transformations

# 1. ReduceByKey: Sum values for each key
reduced_rdd = rdd.reduceByKey(lambda a, b: a + b)

# 2. GroupByKey: Group values by key
grouped_rdd = rdd.groupByKey()

# 3. SortByKey: Sort keys alphabetically
sorted_rdd = reduced_rdd.sortByKey()

# 4. Extract keys and values
keys_rdd = rdd.keys()
values_rdd = rdd.values()

# Actions

print("Original RDD:", rdd.collect())

print("Reduced (Sum by Key):", reduced_rdd.collect())

print("Grouped Values:", [(k, list(v)) for k, v in grouped_rdd.collect()])

print("Sorted by Key:", sorted_rdd.collect())

print("Keys:", keys_rdd.collect())

print("Values:", values_rdd.collect())

# Stop Spark Context
sc.stop()
