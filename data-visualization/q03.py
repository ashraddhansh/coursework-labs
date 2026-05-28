import seaborn as sns
import pandas as pd
import matplotlib.pyplot as plt

df = sns.load_dataset("healthexp")

# Choose latest year available
latest_year = df["Year"].max()
df_year = df[df["Year"] == latest_year]


# Sort for better visualization
df_year = df_year.sort_values(by="Life_Expectancy")

plt.figure(figsize=(8, 5))

plt.scatter(df_year["Life_Expectancy"], df_year["Country"])

plt.xlabel("Life Expectancy")
plt.ylabel("Country")

for i, country in enumerate(df_year["Country"]):
    plt.hlines(y=country,
               xmin=df_year["Life_Expectancy"].min(),
               xmax=df_year["Life_Expectancy"].max(),
               linestyles="dotted")
plt.tight_layout()
plt.savefig("plots/plot_q03.png", dpi=300)
