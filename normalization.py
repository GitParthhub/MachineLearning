import numpy as np
import pandas as pd
from sklearn.preprocessing import Normalizer
dataset="./dataset/ml_students_large_dataset.csv"
df=pd.read_csv(dataset)
features=['Age','Salary']
model=Normalizer()
result=model.fit_transform(df[features])
result_df=pd.DataFrame(result,columns=features)
print(result_df)