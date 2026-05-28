from pyspark.sql import SparkSession
from pyspark.ml.feature import VectorAssembler, StringIndexer
from pyspark.ml.clustering import KMeans
import matplotlib.pyplot as plt

# Initialize Spark
spark = SparkSession.builder \
    .appName("Mall Customer Clustering") \
    .getOrCreate()

# Load Dataset
df = spark.read.csv("file:///home/grayscaledev/Developer/uni/big-data-lab/mall_customers.csv", header=True, inferSchema=True)

# Convert Gender to Numeric
indexer = StringIndexer(inputCol="Gender", outputCol="GenderIndex")
df = indexer.fit(df).transform(df)

# Feature Selection
assembler = VectorAssembler(
    inputCols=["Age", "Annual Income (k$)", "Spending Score (1-100)"],
    outputCol="features"
)

data = assembler.transform(df)

# Train K-Means Model
kmeans = KMeans(k=3, featuresCol="features")  # 3 clusters
model = kmeans.fit(data)

# Predictions (Cluster Assignment)
predictions = model.transform(data)

print("Customer Segments:")
predictions.select(
    "CustomerID",
    "Age",
    "Annual Income (k$)",
    "Spending Score (1-100)",
    "prediction"
).show()

pdf = predictions.select(
    "Annual Income (k$)",
    "Spending Score (1-100)",
    "prediction"
).toPandas()

# Define markers for clusters
markers = ['o', 's', '^', 'D', 'x']

plt.figure()

# Plot each cluster separately with different shapes
for cluster_id in sorted(pdf["prediction"].unique()):
    cluster_data = pdf[pdf["prediction"] == cluster_id]
    
    plt.scatter(
        cluster_data["Annual Income (k$)"],
        cluster_data["Spending Score (1-100)"],
        marker=markers[int(cluster_id)],
        label=f"Cluster {int(cluster_id)}"
    )

# Labels and legend
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score")
plt.title("Customer Segmentation (K-Means)")
plt.legend()

plt.savefig("kmeans_clusters.png")

print("Graph saved as kmeans_clusters.png")
# Cluster Centers
print("Cluster Centers:")
for center in model.clusterCenters():
    print(center)

spark.stop()
