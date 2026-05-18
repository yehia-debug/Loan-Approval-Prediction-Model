import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

# Load
df = pd.read_csv("sample_101_loan_data.csv")

# Remove Loan_ID
df = df.drop("Loan_ID", axis=1)

# Fix dependents
df["Dependents"] = df["Dependents"].replace("3+", 3).astype(int)

# Encode categoricals
encoder = LabelEncoder()
cat_cols = ["Gender", "Married", "Education", "Self_Employed",
            "Property_Area", "Credit_History", "Loan_Status"]

for col in cat_cols:
    df[col] = encoder.fit_transform(df[col].astype(str))

# Prepare data
X = df.drop("Loan_Status", axis=1)
y = df["Loan_Status"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# Train model
model = DecisionTreeClassifier()
model.fit(X_train, y_train)

# 1) Accuracy
accuracy = model.score(X_test, y_test)
print("Accuracy:", accuracy)

# 2) Plot Decision Tree
plt.figure(figsize=(20,12))
plot_tree(model, feature_names=X.columns, filled=True, rounded=True)
plt.show()

# 3) Feature Importance
importances = model.feature_importances_
print("\nFeature Importance:")
for name, importance in zip(X.columns, importances):
    print(f"{name}: {importance}")