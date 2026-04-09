import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
df=pd.read_csv("./dataset/customer_buy_large_dataset.csv")
x=df[['Age','Salary']].values
model=KMeans(n_clusters=5)
clusters=model.fit_predict(x)
plt.scatter(x[:,0],x[:,1],c=clusters,cmap='rainbow',edgecolors='k')
plt.xlabel("Age")
plt.ylabel("Salary")
plt.show()