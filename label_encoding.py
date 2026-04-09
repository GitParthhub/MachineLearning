import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
dataset="./dataset/ml_students_large_dataset.csv"
df=pd.read_csv(dataset)
encoder=LabelEncoder()
df['Department_Encoded']=encoder.fit_transform(df['Department'])
print(df['Department_Encoded'])