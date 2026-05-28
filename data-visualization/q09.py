from wordcloud import WordCloud, STOPWORDS
import matplotlib.pyplot as plt

text = """
data science is powerful and data visualization is important
data helps in decision making and visualization makes it easier
"""

# Add custom stopwords
stopwords = set(STOPWORDS)
stopwords.update(["is", "and", "in"])

wc = WordCloud(
    width=800,
    height=400,
    background_color='white',
    stopwords=stopwords
)

wc.generate(text)

plt.imshow(wc)
plt.axis('off')

plt.savefig("plots/plot_q09.png", dpi=300)
