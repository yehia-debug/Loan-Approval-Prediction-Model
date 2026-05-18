import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier
import matplotlib.pyplot as plt
from sklearn.tree import plot_tree
import matplotlib.pyplot as plt


# ---------------------------
# 1) Load data
# ---------------------------
df = pd.read_csv("sample_101_loan_data.csv")

# Remove Loan_ID
df = df.drop("Loan_ID", axis=1)

# Fix dependents
df["Dependents"] = df["Dependents"].replace("3+", 3).astype(int)

# ---------------------------
# 2) Handle missing values
# ---------------------------

# numeric columns
num_cols = ["ApplicantIncome", "CoapplicantIncome", "LoanAmount", "Loan_Amount_Term", "Dependents"]
for col in num_cols:
    df[col] = df[col].fillna(df[col].median())

# categorical columns
cat_cols = ["Gender", "Married", "Education", "Self_Employed",
            "Property_Area", "Credit_History", "Loan_Status"]
for col in cat_cols:
    df[col] = df[col].fillna(df[col].mode()[0])

# ---------------------------
# 3) Encoding
# ---------------------------
encoder = LabelEncoder()
for col in cat_cols:
    df[col] = encoder.fit_transform(df[col].astype(str))

# ---------------------------
# 4) Split X and y
# ---------------------------
X = df.drop("Loan_Status", axis=1)
y = df["Loan_Status"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)
# ---------------------------
# 5) Train Gradient Boosting
# ---------------------------
model = GradientBoostingClassifier(
    n_estimators=200,
    learning_rate=0.1,
    max_depth=3,
    random_state=42
)

model.fit(X_train, y_train)

# ---------------------------
# 6) Accuracy
# ---------------------------
accuracy = model.score(X_test, y_test)
print("Accuracy:", accuracy)

# ---------------------------
# 7) Feature Importance
# ---------------------------
print("\nFeature Importance:")
for name, importance in zip(X.columns, model.feature_importances_):
    print(f"{name}: {importance}")


plt.figure(figsize=(20,12))
plot_tree(model.estimators_[0, 0], feature_names=X.columns, filled=True)
plt.show()