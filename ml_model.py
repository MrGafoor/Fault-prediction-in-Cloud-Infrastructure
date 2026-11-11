
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

data = pd.read_csv("dataset_fixed.csv")

print("\n Dataset Loaded Successfully")
print(data.head())

data = data.drop(columns=['Time'])

X = data[['Cpu', 'Memory', 'RX_value', 'TX_value']]
y = data['label']

print("\n Features and Labels separated")
print("Features shape:", X.shape)
print("Labels shape:", y.shape)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("\n Feature Scaling Completed")

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,
    y,
    test_size=0.30,
    random_state=42
)

print("\n Data Split Done")
print("Training samples:", X_train.shape[0])
print("Testing samples:", X_test.shape[0])



model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

print("\n Random Forest Model Trained Successfully")


y_pred = model.predict(X_test)

print("\n Prediction Completed")

accuracy = accuracy_score(y_test, y_pred)

print("\n MODEL PERFORMANCE")
print("Accuracy:", accuracy)
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))


importances = model.feature_importances_
features = X.columns

plt.figure(figsize=(7, 4))
plt.barh(features, importances)
plt.xlabel("Importance Score")
plt.ylabel("Features")
plt.title("Feature Importance for Cloud Fault Prediction")
plt.tight_layout()
# plt.show()


#test
sample_input = [[
    0.0045,        
    0.65,   
    90000,        
    120000        
]]

sample_scaled = scaler.transform(sample_input)
prediction = model.predict(sample_scaled)

print("\n SAMPLE PREDICTION RESULT")
if prediction[0] == 1:
    print(" FAULT DETECTED")
else:
    print(" NORMAL STATE")
import matplotlib.pyplot as plt
import numpy as np


importances = model.feature_importances_
features = ['Cpu', 'Memory', 'RX_value', 'TX_value']


plt.figure(figsize=(8,5))
plt.bar(features, importances)
plt.title("Feature Importance for Fault Prediction")
plt.ylabel("Importance Score")
plt.xlabel("System Metrics")
plt.grid(axis='y')

# plt.show()
import joblib

joblib.dump(model, "fault_model.pkl")
joblib.dump(scaler, "scaler.pkl")

print("Model and scaler saved successfully")

