from pyspark.sql import SparkSession
from pyspark.ml.feature import VectorAssembler, StandardScaler, PCA
import matplotlib.pyplot as plt

# Initialize Spark
spark = SparkSession.builder \
    .appName("PCA Multi-Stage Visualization") \
    .getOrCreate()

# Load Dataset
df = spark.read.csv("file:///home/grayscaledev/Developer/uni/big-data-lab/housing.csv", header=True, inferSchema=True)

# Feature Selection
assembler = VectorAssembler(
    inputCols=[
        "MedInc", "HouseAge", "AveRooms", "AveBedrms",
        "Population", "AveOccup", "Latitude", "Longitude"
    ],
    outputCol="features"
)

data = assembler.transform(df)

# Convert to Pandas (Original)
pdf_original = data.select(
    "MedInc", "HouseAge"
).toPandas()

# Plot 1: Original Data
plt.figure()
plt.scatter(pdf_original["MedInc"], pdf_original["HouseAge"])

plt.xlabel("Median Income")
plt.ylabel("House Age")
plt.title("Original Data (2 Features)")

plt.savefig("pca_stage1_original.png")

# Scaling
scaler = StandardScaler(
    inputCol="features",
    outputCol="scaledFeatures",
    withStd=True,
    withMean=True
)

scaled_data = scaler.fit(data).transform(data)

# Plot 2: Scaled Data 2D
pdf_scaled = scaled_data.select("scaledFeatures").toPandas()

x_scaled = [row[0] for row in pdf_scaled["scaledFeatures"]]
y_scaled = [row[1] for row in pdf_scaled["scaledFeatures"]]

plt.figure()
plt.scatter(x_scaled, y_scaled)

plt.xlabel("Scaled Feature 1")
plt.ylabel("Scaled Feature 2")
plt.title("Scaled Data")

plt.savefig("pca_stage2_scaled.png")

# Apply PCA
pca = PCA(k=2, inputCol="scaledFeatures", outputCol="pcaFeatures")

model = pca.fit(scaled_data)
result = model.transform(scaled_data)

print("Explained Variance:", model.explainedVariance)

# Plot 3: PCA Reduced Data
pdf_pca = result.select("pcaFeatures").toPandas()

x_pca = [row[0] for row in pdf_pca["pcaFeatures"]]
y_pca = [row[1] for row in pdf_pca["pcaFeatures"]]

plt.figure()
plt.scatter(x_pca, y_pca)

plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title("PCA Reduced Data")

plt.savefig("pca_stage3_reduced.png")

print("Plots saved:")
print("1. pca_stage1_original.png")
print("2. pca_stage2_scaled.png")
print("3. pca_stage3_reduced.png")

spark.stop()
