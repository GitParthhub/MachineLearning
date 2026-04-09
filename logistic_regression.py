import pandas as pd
import numpy as np
dataset="./dataset/customer_buy_large_dataset.csv"
df=pd.read_csv(dataset)
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import matplotlib.pyplot as plt
x=df[['Age','Salary']].values
y=df['Buy'].values
x_train,x_test,y_train,y_test=train_test_split(x,y)
model=LogisticRegression()
model.fit(x_train,y_train)
x_min,x_max=x[:,0].min()-2,x[:,0].max()+2
y_min,y_max=x[:,1].min()-2000,x[:,1].max()+2000
xx,yy=np.meshgrid(np.arange(x_min,x_max,0.5),
                  np.arange(y_min,y_max,500))
Z=model.predict(np.c_[xx.ravel(),yy.ravel()])
Z=Z.reshape(xx.shape)
plt.contourf(xx,yy,Z,alpha=0.3,cmap='bwr')
plt.scatter(x[:,0],x[:,1],c=y,cmap='bwr')
plt.xlabel("Age")
plt.ylabel("Salary")
plt.show()