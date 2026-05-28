from pyspark.sql import SparkSession
from pyspark.ml.feature import VectorAssembler, StringIndexer
from pyspark.ml.classification import DecisionTreeClassifier
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from graphviz import Digraph

# Initialize Spark
spark = SparkSession.builder \
    .appName("Titanic Decision Tree") \
    .getOrCreate()

# Load Dataset

df = spark.read.csv("file:///home/grayscaledev/Developer/uni/big-data-lab/titanic.csv", header=True, inferSchema=True)


# Data Preprocessing

# Convert 'Sex' (categorical) to numeric
sex_indexer = StringIndexer(inputCol="Sex", outputCol="SexIndex")
df = sex_indexer.fit(df).transform(df)

# Handle missing values (important for Titanic)
df = df.fillna({
    "Age": 0,
    "Fare": 0
})

# Feature Engineering

assembler = VectorAssembler(
    inputCols=["Pclass", "SexIndex", "Age", "Fare"],
    outputCol="features"
)

data = assembler.transform(df)

final_data = data.select("features", "Survived")

# Rename label column
final_data = final_data.withColumnRenamed("Survived", "label")

# Train-Test Split

train_data, test_data = final_data.randomSplit([0.7, 0.3])

# Train Model

dt = DecisionTreeClassifier(featuresCol="features", labelCol="label")

model = dt.fit(train_data)

# Decision Graph

from graphviz import Digraph

def plot_tree_correct(model):
    tree_str = model.toDebugString
    lines = tree_str.split("\n")

    dot = Digraph()
    dot.attr(rankdir='TB', nodesep='0.2', ranksep='0.8')
    dot.attr('node', shape='box', fontsize='12')
    stack = []  # keeps track of parent nodes
    node_id = 0

    for line in lines:
        if not line.strip():
            continue

        indent = len(line) - len(line.lstrip())
        label = line.strip()

        current_id = str(node_id)
        dot.node(current_id, label)

        # Find correct parent based on indentation
        while stack and stack[-1][0] >= indent:
            stack.pop()

        if stack:
            parent_id = stack[-1][1]
            dot.edge(parent_id, current_id)

        stack.append((indent, current_id))
        node_id += 1

    return dot


dot = plot_tree_correct(model)
dot.render("decision_tree", format="svg", cleanup=True)

print("Tree saved as decision_tree.svg")


# Predictions

predictions = model.transform(test_data)

print("Predictions:")
predictions.select("features", "label", "prediction").show()

# Evaluation

evaluator = MulticlassClassificationEvaluator(
    labelCol="label",
    predictionCol="prediction",
    metricName="accuracy"
)

accuracy = evaluator.evaluate(predictions)

print("Accuracy:", accuracy)


# Stop Spark

spark.stop()
