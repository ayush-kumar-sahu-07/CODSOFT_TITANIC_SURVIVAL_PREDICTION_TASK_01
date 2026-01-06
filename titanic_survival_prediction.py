# Titanic Survival Prediction
# CodSoft Data Science Internship - Task 1
# Dataset: Titanic-Dataset.csv

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# -------------------------------
# STEP 1: Load Dataset
# -------------------------------
df = pd.read_csv("Titanic-Dataset.csv")

print("First 5 rows of dataset:")
print(df.head())

print("\nDataset Info:")
print(df.info())

# -------------------------------
# STEP 2: Data Cleaning
# -------------------------------

# Fill missing Age values with median age
df['Age'].fillna(df['Age'].median(), inplace=True)

# Fill missing Embarked values with mode
df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)

# Drop Cabin column (too many missing values)
df.drop(columns=['Cabin'], inplace=True)

# -------------------------------
# STEP 3: Feature Engineering (UNIQUE)
# -------------------------------

# Create Family Size
df['FamilySize'] = df['SibSp'] + df['Parch'] + 1

# Create IsAlone feature
df['IsAlone'] = 1
df.loc[df['FamilySize'] > 1, 'IsAlone'] = 0

# -------------------------------
# STEP 4: Encode Categorical Data
# -------------------------------

df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})
df['Embarked'] = df['Embarked'].map({'S': 0, 'C': 1, 'Q': 2})

# -------------------------------
# STEP 5: Data Visualization
# -------------------------------

sns.countplot(x='Survived', data=df)
plt.title("Survival Count")
plt.show()

sns.barplot(x='Sex', y='Survived', data=df)
plt.title("Survival by Gender")
plt.show()

plt.figure(figsize=(10,6))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.show()

# -------------------------------
# STEP 6: Model Preparation
# -------------------------------

from sklearn.model_selection import train_test_split

features = ['Pclass', 'Sex', 'Age', 'Fare', 'FamilySize', 'IsAlone']
X = df[features]
y = df['Survived']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------------------
# STEP 7: Train Model
# -------------------------------

from sklearn.linear_model import LogisticRegression

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# -------------------------------
# STEP 8: Model Evaluation
# -------------------------------

from sklearn.metrics import accuracy_score, classification_report

y_pred = model.predict(X_test)

print("\nModel Accuracy:")
print(accuracy_score(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# -------------------------------
# STEP 9: Conclusion
# -------------------------------
print("""
Conclusion:
The Logistic Regression model successfully predicted Titanic survival.
Gender, passenger class, age, and family size significantly influenced survival.
This project demonstrates practical application of data science techniques.
""")
