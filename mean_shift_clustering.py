import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import MeanShift
dataset="./dataset/customer_buy_large_dataset.csv"
df=pd.read_csv(dataset)
x=df[['Age','Salary']].values
model=MeanShift()
clusters=model.fit_predict(x)
plt.scatter(x[:,0],x[:,1],c=clusters,cmap='rainbow')
plt.show()