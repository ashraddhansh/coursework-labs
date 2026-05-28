from pyspark import SparkContext

# Initialize Spark Context
sc = SparkContext("local[*]", "Variables Example")

# Local Variable Example

numbers = [1, 2, 3, 4, 5]
rdd = sc.parallelize(numbers)

# Local variable
factor = 2

# Using local variable in map
local_result = rdd.map(lambda x: x * factor)
print("Using Local Variable:", local_result.collect())

# Broadcast Variable Example

# Large dataset (simulated)
lookup = {"a": 1, "b": 2, "c": 3}

# Broadcast variable
broadcast_var = sc.broadcast(lookup)

data = ["a", "b", "c", "a"]
rdd2 = sc.parallelize(data)

# Use broadcast variable
broadcast_result = rdd2.map(lambda x: (x, broadcast_var.value[x]))
print("Using Broadcast Variable:", broadcast_result.collect())

# Accumulator Example

# Create accumulator
acc = sc.accumulator(0)

def count_numbers(x):
    global acc
    acc += x
    return x

rdd.foreach(count_numbers)

print("Accumulator Value (Sum):", acc.value)

# Stop Spark Context
sc.stop()
