import matplotlib.pyplot as plt
months = [
    "January", "February", "March", "April",
    "May", "June", "July", "August",
    "September", "October", "November", "December"
]
average_temp = [13.4, 16.8, 22.4, 29.1, 32.7, 32.9, 29.9, 28.8, 27.9, 25.5, 20.5, 15.3]

plt.bar(months,average_temp)
plt.ylabel("Average Temerature(Celcius)")
plt.xticks(rotation=45, ha='right')
plt.savefig("plots/plot_q01.png", dpi=300)
