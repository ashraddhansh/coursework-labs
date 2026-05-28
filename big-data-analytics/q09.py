from pyspark import SparkContext
from pyspark.streaming import StreamingContext

# Initialize Spark Context
sc = SparkContext("local[*]", "DStream Example")

# Create Streaming Context (batch interval = 5 seconds)
ssc = StreamingContext(sc, 5)

# Create DStream from socket

# Run: nc -lk 9999 before executing program
lines = ssc.socketTextStream("localhost", 9999)

# DStream Transformations

words = lines.flatMap(lambda line: line.split(" "))
pairs = words.map(lambda word: (word, 1))
word_counts = pairs.reduceByKey(lambda a, b: a + b)

# DStream RDD Operation

def process_rdd(rdd):
    if not rdd.isEmpty():
        print("RDD Data:", rdd.collect())

word_counts.foreachRDD(process_rdd)

# Start Streaming

ssc.start()
ssc.awaitTermination()
