import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error
from sklearn.neighbors import KNeighborsRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures
from ucimlrepo import fetch_ucirepo
import seaborn as sns

# In this dataset, the target variable is a categorical variable with 11 different classes. 
# The dataset contains 48 predictors, which are all continuous variables. 
# The goal of this analysis is determine how variables are spaced out between the different classes.

plt.figure(figsize=(10, 6))

df = pd.read_csv(
    "Sensorless_drive_diagnosis.txt",
    sep=r"\s+",
    header = None
)

df.columns = [f"predictor_{i}"  for i in range(1, 49)] + ["target"]

x = df.drop("target", axis = 1)
y = df["target"] #Different classes

#First we seperate the data into training and testing sets. We will use 80% of the data for training and 20% for testing.
x_train, x_test, y_train, y_test = train_test_split(x,y, test_size = 0.2, random_state = 42, stratify = y)
