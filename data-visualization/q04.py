import plotly.express as px
import matplotlib.pyplot as plt

df = px.data.gapminder()
df = df[df["year"] == 2007]

# top 15 most populated countries
df = df.nlargest(15, "pop")

plt.figure(figsize=(10, 6))

plt.scatter(
    df["gdpPercap"],
    df["lifeExp"],
    s=df["pop"] / 1e6,
    alpha=0.6
)

# Labels
for i, country in enumerate(df["country"]):
    plt.text(df["gdpPercap"].iloc[i], df["lifeExp"].iloc[i], country, fontsize=8)

plt.xscale("log")
plt.xlabel("GDP per Capita")
plt.ylabel("Life Expectancy")

plt.savefig("plots/plot_q04.png", dpi=300)
