from pyspark import SparkContext

# Initialize Spark Context
sc = SparkContext("local", "RDD Word Count")

# Create RDD from text file
rdd = sc.textFile("file:///home/grayscaledev/Developer/uni/big-data-lab/input.txt")

# Perform transformations
words = rdd.flatMap(lambda line: line.split(" "))
word_pairs = words.map(lambda word: (word, 1))

# Reduce operation to count words
word_counts = word_pairs.reduceByKey(lambda a, b: a + b)

# Action: collect and print result
output = word_counts.collect()

for word, count in output:
    print(f"{word}: {count}")

# Stop Spark Context
sc.stop()
