# student_performance_prediction.py

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np
import joblib

# Load dataset
df = pd.read_csv("student_performance.csv")

# Encode categorical variables
le = LabelEncoder()
df['Gender'] = le.fit_transform(df['Gender'])
df['Internet'] = le.fit_transform(df['Internet'])

# Feature engineering
df['Performance_Index'] = df['Attendance'] * df['StudyTime']

# Select features
features = ['Gender', 'Age', 'StudyTime', 'Attendance',
            'PreviousScore', 'ParentalEducation',
            'Internet', 'Performance_Index']

X = df[features]
y = df['FinalScore']

# Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42)

# Model
model = RandomForestRegressor(n_estimators=150, max_depth=10,
                              min_samples_split=5, random_state=42)
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Evaluation
print("MAE:", mean_absolute_error(y_test, y_pred))
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred)))
print("R2 Score:", r2_score(y_test, y_pred))

# Save Model
joblib.dump(model, "student_rf_model.pkl")
joblib.dump(scaler, "student_scaler.pkl")
