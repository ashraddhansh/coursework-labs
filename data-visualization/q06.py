import seaborn as sns
import matplotlib.pyplot as plt

# Load dataset
df = sns.load_dataset('titanic')

# Clean data
ages = df['age'].dropna()

# Plot histogram
plt.hist(ages, bins=20, rwidth=0.8)

plt.xticks([20, 40, 60, 80])

plt.xlabel("Age")
plt.ylabel("Number of Passengers")

plt.savefig("plots/plot_q06.png", dpi=300)
