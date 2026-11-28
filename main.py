from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
texts = ["great service", "love this product", "very happy", "terrible service", "hate this product", "very disappointed"]
labels = ["positive"]*3 + ["negative"]*3
model = make_pipeline(CountVectorizer(), MultinomialNB()).fit(texts, labels)
print(model.predict(["great product"]))
# TODO: collect more examples and evaluate on held-out data.
