import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import AgglomerativeClustering
df=pd.read_csv("./dataset/customer_buy_large_dataset.csv")
x=df[['Age','Salary']].values
model=AgglomerativeClustering(n_clusters=4,linkage='ward')
clusters=model.fit_predict(x)
plt.scatter(x[:,0],x[:,1],c=clusters,cmap='rainbow')
plt.show()