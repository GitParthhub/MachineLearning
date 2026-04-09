import numpy as np
import pandas as pd
from sklearn.preprocessing import Binarizer
dataset="./dataset/ml_students_large_dataset.csv"
df=pd.read_csv(dataset)
features=['Salary']
model=Binarizer(threshold=50000)
result=model.fit_transform(df[features])
result_df=pd.DataFrame(result,columns=features)
print(result_df)
