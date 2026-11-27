import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error
from sklearn.neighbors import KNeighborsRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures
from ucimlrepo import fetch_ucirepo

df = pd.read_csv(
    "Sensorless_drive_diagnosis.txt",
    sep=r"\s+",
    header = None
)

df.columns = [f"predictor_{i}"  for i in range(1, 49)] + ["target"]

X = df.drop("target", axis = 1)
y = df["target"]

print(X, y)