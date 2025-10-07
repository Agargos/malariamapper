import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, roc_auc_score

# --- Step 1: Create or load a dataset ---
def create_dataset(n=200):
    """Generate fake environmental data for malaria risk prediction"""
    np.random.seed(42)
    rainfall = np.random.normal(120, 30, n)
    temperature = np.random.normal(28, 3, n)
    vegetation = np.random.uniform(0.2, 0.9, n)
    population = np.random.randint(100, 10000, n)
    
    # Label: High risk if rainfall + vegetation are high
    risk = (rainfall * 0.5 + vegetation * 50 + temperature * 1.5 + population * 0.001) > 130
    risk = risk.astype(int)
    
    data = pd.DataFrame({
        "rainfall": rainfall,
        "temperature": temperature,
        "vegetation": vegetation,
        "population": population,
        "risk": risk
    })
    return data

# --- Step 2: Load / Clean Data ---
df = create_dataset()
print("First 5 rows:\n", df.head())
print("\nSummary statistics:\n", df.describe())

# --- Step 3: Split Data ---
X = df[["rainfall", "temperature", "vegetation", "population"]]
y = df["risk"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --- Step 4: Train Model ---
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# --- Step 5: Evaluate ---
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print("\nAccuracy:", accuracy)
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# --- Step 6: Confusion Matrix ---
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix for Malaria Risk Prediction")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# --- Step 7: Feature Importance ---
importance = model.feature_importances_
plt.figure(figsize=(6,4))
plt.barh(X.columns, importance)
plt.title("Feature Importance")
plt.xlabel("Importance")
plt.show()
