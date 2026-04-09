import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt
dataset="./dataset/linear_regression_house_prices.csv"
df=pd.read_csv(dataset)
x=df[['Area']]
y=df['Price']
model=LinearRegression()
model.fit(x,y)
predicted_values=model.predict(x)
plt.scatter(x,y,label="Actual price",color="blue")
plt.plot(x,predicted_values,color="red",label="Predicted Prices")
plt.xlabel("Area")
plt.ylabel("Price")
plt.show()
