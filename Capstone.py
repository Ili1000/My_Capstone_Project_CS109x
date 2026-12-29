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

# Visualizing the distribution of the target variable
sns.countplot(data=df, x="target")

plt.title("Number of Observations per Class")
plt.xlabel("Class")
plt.ylabel("Number of Observations")
plt.show()

# Visualizing the distribution of predictor_1 across different classes  
sns.boxplot(
    data = df,
    x = "target",
    y = "predictor_1"
)

plt.title("Predictor 1 Distribution Across Classes")
plt.xlabel("Class")
plt.ylabel("Predictor 1")
plt.show()

#Frome these observations, we can see that the determinants are nice and evenly spaced out between the different classes. 
#This is a good sign that the predictors are informative and can help in distinguishing between the different classes.
#We can also see that there are some outliers in the data, which may need to be addressed before building a model.