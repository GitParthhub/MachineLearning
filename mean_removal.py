import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
dataset="./dataset/ml_students_large_dataset.csv"
df=pd.read_csv(dataset)
features=['Age','Salary']
model=StandardScaler()
result=model.fit_transform(df[features])
result_df=pd.DataFrame(result,columns=features)
print(result_df)