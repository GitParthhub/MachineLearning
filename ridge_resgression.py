import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
import matplotlib.pyplot as plt
dataset="./dataset/linear_regression_house_prices.csv"
df=pd.read_csv(dataset)
x=df[['Area']]
y=df['Price']
model=Ridge(alpha=1.0)
model.fit(x,y)
predicted_values=model.predict(x)
plt.scatter(x,y,color='blue',label='Actual')
plt.plot(x,predicted_values,color='red',label='predicted')
plt.xlabel("Area")
plt.ylabel("Price")
plt.title("Actual vs predicted")
plt.show()