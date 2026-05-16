import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# 1. Dummy Data Creation (Study Hours, Attendance, Previous Score -> Final Grade)
data = {
    'Study_Hours': [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21],
    'Attendance_Percentage': [60, 65, 70, 72, 75, 78, 80, 82, 85, 86, 88, 90, 91, 92, 94, 95, 96, 97, 98, 99],
    'Prev_Score': [50, 55, 60, 62, 65, 68, 70, 72, 75, 76, 78, 80, 82, 84, 86, 88, 90, 92, 94, 96],
    'Final_Grade': [52, 57, 59, 64, 66, 69, 72, 74, 77, 79, 81, 83, 85, 86, 89, 91, 93, 95, 97, 98]
}
df = pd.DataFrame(data)

# 2. Features and Target Separation
X = df[['Study_Hours', 'Attendance_Percentage', 'Prev_Score']]
y = df['Final_Grade']

# 3. Data Splitting (Train and Test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Model Training
model = LinearRegression()
model.fit(X_train, y_train)

# 5. Prediction and Evaluation
predictions = model.predict(X_test)
print("Project 01: Student Academic Performance Prediction")
print("--------------------------------------------------")
print("Predicted Grades for Test Set:", np.round(predictions, 1))
print("Actual Grades for Test Set:", y_test.values)
print("Model R2 Score (Accuracy Metric):", round(r2_score(y_test, predictions), 2))
