import numpy as np
import matplotlib.pyplot as plt

years = ["2020", "2021", "2022"]

test_score = [116, 536, 265]
odi_score = [431, 129, 302]
t20_score = [295, 299, 781]

x = np.arange(len(years))
width = 0.25

plt.figure(figsize=(8, 5))

# Plot bars
plt.bar(x - width, test_score, width, label='Test')
plt.bar(x, odi_score, width, label='ODI')
plt.bar(x + width, t20_score, width, label='T20')

# Labels and title
plt.xlabel("Year")
plt.ylabel("Runs")

# X-axis ticks
plt.xticks(x, years)

# Legend
plt.legend()

plt.tight_layout()
plt.savefig("plots/plot_q02.png", dpi=300)
