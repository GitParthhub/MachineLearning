import pandas as pd
import numpy as np
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt
dataset="./dataset/linear_regression_house_prices.csv"
df=pd.read_csv(dataset)
x=df[['Area']]
y=df['Price']
poly=PolynomialFeatures(degree=2)
x_poly=poly.fit_transform(x)
model=LinearRegression()
model.fit(x_poly,y)
predicted_values=model.predict(x_poly)
plt.scatter(x,y,color='blue',label='Actual')
plt.plot(x,predicted_values,color='red',label='predicted')
plt.xlabel("Area")
plt.ylabel("Price")
plt.title("Actual vs predicted")
plt.show()