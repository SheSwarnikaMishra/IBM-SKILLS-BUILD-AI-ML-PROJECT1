import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score, f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
import warnings

# Ignore warnings
warnings.filterwarnings("ignore")

# Step 1: Load the dataset
df = pd.read_csv("adult 3.csv")

# Step 2: Preprocessing
df.replace("?", np.nan, inplace=True)
df.dropna(inplace=True)
if 'fnlwgt' in df.columns:
    df.drop('fnlwgt', axis=1, inplace=True)

# Encoding categorical variables
label_encoders = {}
for column in df.select_dtypes(include='object').columns:
    le = LabelEncoder()
    df[column] = le.fit_transform(df[column])
    label_encoders[column] = le

# Step 3: Train/test split
X = df.drop("income", axis=1)
y = df["income"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 4: Model definitions
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(),
    "Random Forest": RandomForestClassifier(),
    "KNN": KNeighborsClassifier(),
    "Naive Bayes": GaussianNB()
}

results = []

# Step 5: Training & evaluation loop
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    print(f"\n{name} Results:")
    print(classification_report(y_test, y_pred))
    results.append((name, acc, f1))

# Step 6: Display tabular results
print("\nModel Performance:\n")
print("{:<20s} {:<10s} {:<10s}".format("Model", "Accuracy", "F1 Score"))
for name, acc, f1 in sorted(results, key=lambda x: x[1], reverse=True):
    print("{:<20s} {:.6f}  {:.6f}".format(name, acc, f1))

# Optional: Visualization of performance
try:
    # Visualization of model accuracy
    model_names = [r[0] for r in results]
    accs = [r[1] for r in results]
    f1s = [r[2] for r in results]
    plt.figure(figsize=(8, 5))
    sns.barplot(x=model_names, y=accs, color='skyblue')
    plt.title('Model Accuracies')
    plt.ylabel('Accuracy')
    plt.xlabel('Model')
    plt.ylim(0, 1)
    plt.show()
except Exception as e:
    print(f"Optional plotting failed: {e}")
