import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
data={
    "text":["I Love this movie",
            "This film is terrible",
            "Amazing Acting",
            "I hate this movie"],
            "label":["positive",
                     "negative",
                     "positive",
                     "negative"]
}
df=pd.DataFrame(data)
vectorizer=CountVectorizer()
x=vectorizer.fit_transform(df["text"])
y=df["label"]
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2)
model=MultinomialNB()
model.fit(x_train,y_train)
predcited_label=model.predict(vectorizer.transform(["I hate this film"]))
print(predcited_label)