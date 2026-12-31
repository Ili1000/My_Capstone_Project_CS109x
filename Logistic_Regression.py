from matplotlib import cm
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import sklearn
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_validate, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report  
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

df = pd.read_csv(
    "Sensorless_drive_diagnosis.txt",
    sep=r"\s+",
    header = None
)

df.columns = [f"predictor_{i}"  for i in range(1, 49)] + ["target"]

x = df.drop("target", axis = 1)
y = df["target"] #Different classes

x_train, x_test, y_train, y_test = train_test_split(x,y, test_size = 0.2, random_state = 42, stratify = y)

model = Pipeline([
    ('scaler', StandardScaler()),
    ('logistic', sklearn.linear_model.LogisticRegression(max_iter=1000, random_state=42))
])

validation = cross_validate(
    model,
    x_train,
    y_train,
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
    n_jobs=-1
)

model.fit(x_train, y_train)
y_pred = model.predict(x_test)

print(classification_report(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred)
ConfusionMatrixDisplay(cm).plot(cmap=plt.cm.Blues)
plt.show()


