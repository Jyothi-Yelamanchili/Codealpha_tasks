import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix

# Load dataset
data = pd.read_csv("diabetes.csv")

# Show first 5 rows
print(data.head())

# GRAPH 1: Disease Count

plt.figure(figsize=(5,5))

sns.countplot(x='Outcome', data=data)

plt.title("Disease Count")
plt.xlabel("Outcome")
plt.ylabel("Count")

plt.show()


# GRAPH 2: Correlation Heatmap

plt.figure(figsize=(10,8))

sns.heatmap(data.corr(), annot=True, cmap='coolwarm')

plt.title("Correlation Heatmap")

plt.show()

# Separate features and labels
X = data.drop("Outcome", axis=1)
y = data["Outcome"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Feature scaling
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Create model
model = LogisticRegression()

# Train model
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy:", accuracy)

# ==============================
# GRAPH 3: Accuracy Graph
# ==============================

plt.figure(figsize=(5,5))

plt.bar(["Accuracy"], [accuracy])

plt.ylim(0,1)

plt.title("Model Accuracy")

plt.show()

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)

# ==============================
# GRAPH 4: Confusion Matrix Heatmap
# ==============================

plt.figure(figsize=(6,5))

sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.show()

# Custom Patient Prediction
patient = pd.DataFrame(
    [[2,120,70,20,85,28.5,0.5,35]],
    columns=X.columns
)

patient = scaler.transform(patient)

prediction = model.predict(patient)

# Final Result
if prediction[0] == 1:
    print("\nDisease Detected")
else:
    print("\nNo Disease Detected")
