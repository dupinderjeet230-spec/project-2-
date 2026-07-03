import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree

warnings.filterwarnings("ignore")

DATA_PATH = os.path.join(os.path.dirname(__file__), "heart.csv")
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load data
heart_df = pd.read_csv(DATA_PATH)

# Prepare features and target
X = heart_df.drop(columns=["target"])
y = heart_df["target"]

# Split into train and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 1) Decision Tree model
clf_tree = DecisionTreeClassifier(random_state=42, max_depth=3)
clf_tree.fit(X_train, y_train)

# 2) Random Forest model
clf_forest = RandomForestClassifier(n_estimators=200, random_state=42)
clf_forest.fit(X_train, y_train)

# Evaluate both models

def evaluate_model(model, X_test, y_test, name):
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    prec = precision_score(y_test, preds, zero_division=0)
    rec = recall_score(y_test, preds, zero_division=0)
    print(f"\n{name}")
    print("-" * len(name))
    print(f"Accuracy : {acc:.3f}")
    print(f"Precision: {prec:.3f}")
    print(f"Recall   : {rec:.3f}")
    print("Classification Report:")
    print(classification_report(y_test, preds))
    return acc, prec, rec


print("Heart Disease Risk Assessment")
print("=" * 32)
print("Dataset shape:", heart_df.shape)
print("Target distribution:\n", y.value_counts().to_string())

# Evaluate models
evaluate_model(clf_tree, X_test, y_test, "Decision Tree")
evaluate_model(clf_forest, X_test, y_test, "Random Forest")

# Visualize decision tree
plt.figure(figsize=(16, 8))
plot_tree(
    clf_tree,
    feature_names=X.columns,
    class_names=["No Disease", "Disease"],
    filled=True,
    rounded=True,
)
plt.title("Decision Tree for Heart Disease Prediction")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "decision_tree.png"), dpi=300)
plt.close()

# Feature importance from random forest
feature_importance = pd.Series(clf_forest.feature_importances_, index=X.columns).sort_values(ascending=False)

plt.figure(figsize=(10, 6))
feature_importance.head(10).plot(kind="bar", color="steelblue")
plt.title("Top 10 Feature Importances from Random Forest")
plt.ylabel("Importance")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "feature_importance.png"), dpi=300)
plt.close()

print("\nSaved plots:")
print(os.path.join(OUTPUT_DIR, "decision_tree.png"))
print(os.path.join(OUTPUT_DIR, "feature_importance.png"))
print("\nTop feature importances:")
print(feature_importance.head(10).to_string())
