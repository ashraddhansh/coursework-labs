import seaborn as sns
import matplotlib.pyplot as plt

# Load dataset
df = sns.load_dataset("flights")


df["month"] = df["month"].str.capitalize()

sns.boxplot(x="month", y="passengers", data=df)

plt.xlabel("Month")
plt.ylabel("No. of Passengers")

plt.savefig("plots/plot_q07.png", dpi=300)
