# Step 1: Import Libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score


# Step 2: Load Dataset
df = pd.read_csv("dataset.csv")

print("✅ First 5 Rows:")
print(df.head())

print("\n✅ Dataset Info:")
print(df.info())


# Step 3: Handle Missing Values
df.fillna(df.mean(numeric_only=True), inplace=True)


# Step 4: Encode Categorical Columns
encoder = LabelEncoder()

categorical_cols = [
    'person_home_ownership',
    'loan_intent',
    'loan_grade',
    'cb_person_default_on_file'
]

for col in categorical_cols:
    df[col] = encoder.fit_transform(df[col])


# Step 5: Separate Features & Target
target_column = "loan_status"

X = df.drop(target_column, axis=1)
y = df[target_column]


# Step 6: Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)


# Step 7: Feature Scaling
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


# Step 8: Train Model
model = LogisticRegression(max_iter=2000)
model.fit(X_train, y_train)


# Step 9: Prediction
y_pred = model.predict(X_test)


# Step 10: Evaluation
print("\nAccuracy:")
print(accuracy_score(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nROC-AUC Score:")
print(roc_auc_score(y_test, y_pred))


# =========================
# 📊 Step 11: Visualization
# =========================

# 1. Loan Status Distribution
plt.figure(figsize=(6,4))
sns.countplot(x=y)
plt.title("Loan Status Distribution (0=Default, 1=Repaid)")
plt.show()


# 2. Correlation Heatmap
plt.figure(figsize=(10,6))
sns.heatmap(df.corr(), annot=True, cmap="coolwarm")
plt.title("Feature Correlation")
plt.show()


# 3. Income vs Loan Amount
plt.figure(figsize=(6,4))
sns.scatterplot(x=df['person_income'], y=df['loan_amnt'], hue=df['loan_status'])
plt.title("Income vs Loan Amount")
plt.show()


# 4. Age Distribution
plt.figure(figsize=(6,4))
sns.histplot(df['person_age'], bins=20, kde=True)
plt.title("Age Distribution")
plt.show()
