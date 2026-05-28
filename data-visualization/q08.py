import matplotlib.pyplot as plt

# Data
labels = ['Food', 'Rent', 'Transport', 'Books', 'Entertainment']
values = [4000, 6000, 2000, 1000, 1000]

# Plot
plt.pie(values, labels=labels, autopct='%1.1f%%')


plt.savefig("plots/plot_q08.png", dpi=300)
