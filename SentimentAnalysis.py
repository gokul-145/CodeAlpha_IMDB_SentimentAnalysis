import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

df = pd.read_csv('/content/IMDB Dataset.csv')

print(df.head())
print(df.shape)

x = df['review']
y = df['sentiment']

cv = CountVectorizer(max_features=5000)

x = cv.fit_transform(x)

x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42
)

model = LogisticRegression(max_iter=1000)

model.fit(x_train, y_train)

pred = model.predict(x_test)

print("Accuracy Score:")
print(accuracy_score(y_test, pred))

print("\nClassification Report:")
print(classification_report(y_test, pred))

sample_reviews = [
    "This movie was excellent and amazing",
    "This movie was boring and terrible"
]

sample_reviews = cv.transform(sample_reviews)

predictions = model.predict(sample_reviews)

for review, prediction in zip(
    [
        "This movie was excellent and amazing",
        "This movie was boring and terrible"
    ],
    predictions
):
    print("Review:", review)
    print("Sentiment:", prediction)
    print()