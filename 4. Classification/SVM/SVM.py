# =========================
# Step 0: Import Libraries
# =========================

import pandas as pd               # For data handling
import numpy as np                # For numerical operations

from sklearn.model_selection import train_test_split  # For splitting dataset
from sklearn.preprocessing import StandardScaler      # For feature scaling
from sklearn.svm import SVC                           # Support Vector Classifier
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report  # Evaluation

# =========================
# Step 1: Load the Dataset
# =========================

# For demonstration, let's use the classic Iris dataset
from sklearn.datasets import load_iris
data = load_iris()

X = data.data    # Features (sepal/petal length & width)
y = data.target  # Labels (species)

# =========================
# Step 2: Split Data
# =========================

# Split dataset into training and testing sets
# test_size=0.3 → 30% test, 70% train
# random_state=42 → ensures reproducible results
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# =========================
# Step 3: Feature Scaling
# =========================

# SVM is sensitive to feature scales, so we scale data
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)  # Fit on training data and transform
X_test = scaler.transform(X_test)        # Transform test data with the same scaler

# =========================
# Step 4: Create and Train SVM Model
# =========================

# SVC parameters:
# kernel='linear' → linear decision boundary
# kernel='rbf' → non-linear boundary
# C → regularization parameter (higher C = less regularization): 
# C: "How much do we punish mistakes on training data?"
# gamma (computed by sklearn) → kernel coefficient for linear/rbf/poly/sigmoid: 
# gamma: "How far does one point influence the boundary?"
model = SVC(kernel='rbf', C=1.0, gamma='scale', random_state=42)

# Train the model on the training data
model.fit(X_train, y_train)

# =========================
# Step 5: Make Predictions
# =========================

y_pred = model.predict(X_test)  # Predict labels for test set

# =========================
# Step 6: Evaluate the Model
# =========================

# 1. Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:")
print(cm)

# 2. Accuracy
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy:.4f}")

# 3. Detailed classification report (Precision, Recall, F1-score)
print("Classification Report:")
print(classification_report(y_test, y_pred, target_names=data.target_names))