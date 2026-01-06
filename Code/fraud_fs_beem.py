# -------------------------------------------------------
# Fraud Detection using FS-BEEM
# Feature-Selected Balanced Ensemble Machine Learning
# -------------------------------------------------------

print("=== FS-BEEM SCRIPT STARTED ===")

import pandas as pd
import numpy as np

import matplotlib
matplotlib.use("TkAgg")

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from imblearn.over_sampling import SMOTE

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve
)

# -------------------------------
# 1. Load Dataset
# -------------------------------
data = pd.read_csv("creditcard.csv")
print("Dataset loaded:", data.shape)

X = data.drop("Class", axis=1)
y = data["Class"]

# -------------------------------
# 2. Train Test Split
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# -------------------------------
# 3. Feature Scaling
# -------------------------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# -------------------------------
# 4. Handle Imbalanced Data
# -------------------------------
smote = SMOTE(random_state=42)
X_train_bal, y_train_bal = smote.fit_resample(X_train_scaled, y_train)

# -------------------------------
# 5. Feature Selection
# -------------------------------
mi_scores = mutual_info_classif(X_train_bal, y_train_bal)
top_features = np.argsort(mi_scores)[-15:]

X_train_sel = X_train_bal[:, top_features]
X_test_sel = X_test_scaled[:, top_features]

# -------------------------------
# 6. Train Base Models
# -------------------------------
lr = LogisticRegression(max_iter=1000)
rf = RandomForestClassifier(n_estimators=120, random_state=42)
xgb = XGBClassifier(
    eval_metric="logloss",
    use_label_encoder=False,
    random_state=42
)

models = {
    "Logistic Regression": lr,
    "Random Forest": rf,
    "XGBoost": xgb
}

predictions = []
weights = []

for name, model in models.items():
    print(f"Training {name}...")
    model.fit(X_train_sel, y_train_bal)
    prob = model.predict_proba(X_test_sel)[:, 1]
    predictions.append(prob)
    weights.append(1)

print("Model training completed")

# -------------------------------
# 7. FS-BEEM Weighted Voting
# -------------------------------
final_prob = np.average(predictions, axis=0, weights=weights)
final_pred = (final_prob > 0.5).astype(int)

# -------------------------------
# 8. Evaluation
# -------------------------------
print("\nClassification Report (FS-BEEM):\n")
print(classification_report(y_test, final_pred))

roc_score = roc_auc_score(y_test, final_pred)
print("ROC-AUC Score:", roc_score)

# -------------------------------
# 9. Confusion Matrix
# -------------------------------
print("Displaying Confusion Matrix")
cm = confusion_matrix(y_test, final_pred)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix - FS-BEEM")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show(block=True)

# -------------------------------
# 10. ROC Curve
# -------------------------------
print("Displaying ROC Curve")
fpr, tpr, _ = roc_curve(y_test, final_prob)
plt.plot(fpr, tpr, label=f"AUC = {roc_score:.2f}")
plt.plot([0, 1], [0, 1], "--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - FS-BEEM")
plt.legend()
plt.show(block=True)

print("=== FS-BEEM SCRIPT FINISHED ===")
