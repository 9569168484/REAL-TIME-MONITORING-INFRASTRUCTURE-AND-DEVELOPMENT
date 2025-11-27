# 📦 Import Libraries
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, classification_report, f1_score,
    precision_score, recall_score, confusion_matrix
)
import seaborn as sns
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

# 🧩 Load Dataset
df = pd.read_csv('/content/dataset1000.csv')

# 🎯 Encode Target Variable
label_encoder = LabelEncoder()
df['status_encoded'] = label_encoder.fit_transform(df['status'])

# 📊 Prepare Features & Labels
X = df.drop(columns=['timestamp', 'status', 'status_encoded'])
y = df['status_encoded']

# 🔄 Normalize Features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 🧪 Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, stratify=y, random_state=42
)

# ------------------ 🔍 FUZZIFICATION ------------------
def gaussian_mf(x, c, sigma):
    return np.exp(-0.5 * ((x - c) / sigma) ** 2)

def fuzzify(X, n_sets=3):
    X_fuzzy = []
    for i in range(X.shape[1]):
        col = X[:, i]
        col_min, col_max = col.min(), col.max()
        centers = np.linspace(col_min, col_max, n_sets)
        sigma = (col_max - col_min) / (2 * n_sets)
        fuzzified = np.stack([gaussian_mf(col, c, sigma) for c in centers], axis=1)
        X_fuzzy.append(fuzzified)
    return np.hstack(X_fuzzy)

# ⚙️ Apply Fuzzification
X_train_fuzzy = fuzzify(X_train)
X_test_fuzzy = fuzzify(X_test)

# ------------------ 🤖 NEURO-FUZZY (MLP) ------------------
mlp_clf = MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=500, random_state=42)
mlp_clf.fit(X_train_fuzzy, y_train)
y_pred_mlp = mlp_clf.predict(X_test_fuzzy)

# ------------------ 🧠 SVM CLASSIFIER ------------------
svm_clf = SVC(kernel='rbf', C=1, gamma='scale', random_state=42)
svm_clf.fit(X_train_fuzzy, y_train)
y_pred_svm = svm_clf.predict(X_test_fuzzy)

# ------------------ 📈 EVALUATION ------------------
# MLP Metrics
mlp_accuracy = accuracy_score(y_test, y_pred_mlp)
mlp_precision = precision_score(y_test, y_pred_mlp, average='weighted')
mlp_recall = recall_score(y_test, y_pred_mlp, average='weighted')
mlp_f1 = f1_score(y_test, y_pred_mlp, average='weighted')
mlp_cm = confusion_matrix(y_test, y_pred_mlp)

# SVM Metrics
svm_accuracy = accuracy_score(y_test, y_pred_svm)
svm_precision = precision_score(y_test, y_pred_svm, average='weighted')
svm_recall = recall_score(y_test, y_pred_svm, average='weighted')
svm_f1 = f1_score(y_test, y_pred_svm, average='weighted')
svm_cm = confusion_matrix(y_test, y_pred_svm)

# ------------------ 📊 CONFUSION MATRICES ------------------
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
sns.heatmap(mlp_cm, annot=True, fmt='d', cmap='Blues', xticklabels=label_encoder.classes_, yticklabels=label_encoder.classes_)
plt.title('MLP Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')

plt.subplot(1, 2, 2)
sns.heatmap(svm_cm, annot=True, fmt='d', cmap='Greens', xticklabels=label_encoder.classes_, yticklabels=label_encoder.classes_)
plt.title('SVM Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')

plt.tight_layout()
plt.savefig("confusion_matrices.png")
plt.close()

# ------------------ 📈 COMPARATIVE PERFORMANCE GRAPH ------------------
metrics = ['Accuracy', 'Precision', 'Recall', 'F1 Score']
mlp_scores = [mlp_accuracy, mlp_precision, mlp_recall, mlp_f1]
svm_scores = [svm_accuracy, svm_precision, svm_recall, svm_f1]

x = np.arange(len(metrics))
bar_width = 0.35

plt.figure(figsize=(8, 6))
plt.bar(x - bar_width / 2, mlp_scores, bar_width, label='Neuro-Fuzzy (MLP)', color='skyblue')
plt.bar(x + bar_width / 2, svm_scores, bar_width, label='SVM', color='lightgreen')
plt.xticks(x, metrics)
plt.ylabel("Score")
plt.ylim(0, 1.1)
plt.title("Model Performance Comparison")
plt.legend()
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.savefig("model_comparison.png")
plt.close()