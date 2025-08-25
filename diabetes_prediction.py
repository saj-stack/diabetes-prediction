# Diabetes Prediction (Decision Tree)

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# Dataset
data = {
    "age": [22, 28, 34, 39, 42, 47, 51, 55, 59, 63, 67, 71, 75, 80, 85],
    "bmi": [19, 21, 23, 25, 27, 29, 31, 33, 35, 37, 28, 32, 30, 26, 24],
    "glucose_level": [82, 95, 110, 120, 135, 145, 155, 165, 175, 185, 190, 200, 210, 220, 230],
    "diabetes": ["no", "no", "no", "no", "no", "no", "no","yes", "yes", "yes", "yes", "yes", "yes", "yes", "yes"]
}

# DataFrame conversion and labeling
medical_data = pd.DataFrame(data)
medical_data["diabetes"] = medical_data["diabetes"].map({"no": 0, "yes": 1})

# Features and Target
X = medical_data[["age", "bmi", "glucose_level"]]
y = medical_data["diabetes"]

# Train and Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=50
)

# Train model
model = DecisionTreeClassifier(random_state=50)
model.fit(X_train, y_train)

# Accuracy
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print("Model Accuracy:", round(accuracy * 100, 2), "%")

# User input
print("\nEnter the following details")
age = int(input("Age: "))
bmi = float(input("BMI (Body Mass Index): "))
glucose = float(input("Glucose level (mg/dL): "))

# Prediction
new_patient = pd.DataFrame({
    "age": [age],
    "bmi": [bmi],
    "glucose_level": [glucose]
})

prediction = model.predict(new_patient)

# Result
print("\nPrediction:", "Diabetes Detected" if prediction[0] == 1 else "No Signs of Diabetes")