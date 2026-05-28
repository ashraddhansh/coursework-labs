from pyspark.sql import SparkSession
from pyspark.sql.functions import col, avg, max, min, count

# Initialize Spark
spark = SparkSession.builder \
    .appName("Twitter Data Analysis") \
    .getOrCreate()

# Step 1: Load Data (Transfer)
df = spark.read.option("header", "true") \
    .option("inferSchema", "true") \
    .option("multiLine", "true") \
    .option("escape", '"') \
    .csv("file:///home/grayscaledev/Developer/uni/big-data-lab/twitter_dataset.csv")

# Step 2: Data Cleaning
df = df.dropna()

# Convert numeric columns (safety)
df = df.withColumn("Retweets", col("Retweets").cast("int"))
df = df.withColumn("Likes", col("Likes").cast("int"))

# Step 3: Basic Summary
print("Summary Statistics:")
df.describe(["Retweets", "Likes"]).show(5)

# Step 4: Total Tweets
total_tweets = df.count()
print("Total Tweets:", total_tweets)

# Step 5: Average Engagement
avg_likes = df.select(avg("Likes")).first()[0]
avg_retweets = df.select(avg("Retweets")).first()[0]

print("Average Likes:", avg_likes)
print("Average Retweets:", avg_retweets)

# Step 6: Most Popular Tweet
top_tweet = df.orderBy(col("Likes").desc()).select("Text", "Likes").first()

print("Most Liked Tweet:")
print(top_tweet)

# Step 7: Top Users by Activity
top_users = df.groupBy("Username") \
    .agg(count("*").alias("TweetCount")) \
    .orderBy(col("TweetCount").desc())

print("Top Users:")
top_users.show(5)

# Step 8: Engagement Analysis
df = df.withColumn("Engagement", col("Likes") + col("Retweets"))

top_engagement = df.orderBy(col("Engagement").desc())

print("Top Engagement Tweets:")
top_engagement.select("Username", "Text", "Engagement").show(5,truncate=False)

# Step 9: Save Results (Transfer Output)
top_users.write.mode("overwrite").csv(
    "file:///home/grayscaledev/Developer/uni/big-data-lab/output/top_users"
)

spark.stop()
