import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn import pipeline
from sklearn.metrics import classification_report, mean_squared_error
from sklearn.neighbors import KNeighborsRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_validate, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from ucimlrepo import fetch_ucirepo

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

#Training the model for various k values

k_values = list(range(1, 21))

f1_scores, acc_scores = [],[]

for k in k_values:
    model = Pipeline([
        ('scaler', StandardScaler()),
        ('knn', KNeighborsClassifier(n_neighbors=k))
    ])

    validation = cross_validate(
        model,
        x_train,
        y_train,
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        scoring = {'f1_macro': 'f1_macro', 'acc': 'accuracy'},
    )

    f1_scores.append(validation['test_f1_macro'].mean())
    acc_scores.append(validation['test_acc'].mean())


plt.figure(figsize=(10, 6))
plt.plot(k_values, f1_scores, marker='o', label='F1 Score')
plt.xlabel('k')
plt.ylabel('F1 Score')
plt.title('KNN Performance vs. k')
plt.legend()
plt.show()

#Getting the best k value based on f1 score
best_k = k_values[np.argmax(f1_scores)]

print(f"Best k value based on f1 score: {best_k}")
print(f"Best f1 score: {max(f1_scores)}")
print(f"Best accuracy score: {max(acc_scores)}")

best_model = Pipeline([
    ('scaler', StandardScaler()),
    ('knn', KNeighborsClassifier(n_neighbors=best_k))
])

best_model.fit(x_train, y_train)

#Making confusion matrix for the best model
y_pred = best_model.predict(x_test)

print("Classification Report:")
print(classification_report(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=best_model.classes_) 
disp.plot(cmap=plt.cm.Blues)
plt.show()   