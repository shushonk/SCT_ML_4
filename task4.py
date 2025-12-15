# filename: task4_hand_gesture_graphs.py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn import svm
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

# ========== 1. CREATE DATA & TRAIN MODEL ==========
np.random.seed(42)
gestures = ['thumbs_up', 'peace', 'ok', 'fist', 'open_palm', 'pointing', 'rock', 'like', 'dislike', 'stop']

# Create 1000 samples
data = []
for i in range(1000):
    gesture = gestures[i % len(gestures)]
    
    features = np.random.randn(20) * 0.5
    
    # Add gesture patterns
    patterns = {
        'thumbs_up': [1.5, 0.8, 0.3], 'peace': [0.2, 1.5, 0.4], 'ok': [0.3, 0.4, 1.5],
        'fist': [0.1, 0.2, 1.3], 'open_palm': [0.4, 0.3, 0.2], 'pointing': [1.2, 0.5, 0.4],
        'rock': [0.6, 1.2, 0.8], 'like': [0.8, 0.3, 1.2], 'dislike': [0.3, 0.7, 0.4],
        'stop': [0.5, 0.6, 1.1]
    }
    
    pattern = patterns[gesture]
    for j in range(3):
        features[j] += pattern[j]
    
    row = {'gesture': gesture}
    for j in range(20):
        row[f'feature_{j+1}'] = round(features[j], 4)
    data.append(row)

df = pd.DataFrame(data)
feature_cols = [f'feature_{i}' for i in range(1, 21)]
X = df[feature_cols].values
y = df['gesture'].values

le = LabelEncoder()
y_encoded = le.fit_transform(y)

X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train SVM
svm_model = svm.SVC(kernel='rbf', C=10, gamma='scale', random_state=42)
svm_model.fit(X_train_scaled, y_train)
y_pred = svm_model.predict(X_test_scaled)
accuracy = accuracy_score(y_test, y_pred)

# ========== 2. CREATE 2 GRAPHS ==========
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 7))
fig.suptitle('Hand Gesture Recognition Results', fontsize=18, fontweight='bold', y=1.05)

# GRAPH 1: Confusion Matrix Heatmap
ax1 = plt.subplot(1, 2, 1)
cm = confusion_matrix(y_test, y_pred)
cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

sns.heatmap(cm_normalized, annot=True, fmt='.2f', cmap='YlOrRd',
           xticklabels=le.classes_, yticklabels=le.classes_,
           ax=ax1, cbar_kws={'label': 'Normalized Count'})

ax1.set_xlabel('Predicted Gesture', fontsize=13, fontweight='bold')
ax1.set_ylabel('True Gesture', fontsize=13, fontweight='bold')
ax1.set_title(f'Confusion Matrix\nAccuracy: {accuracy:.2%}', fontsize=15, fontweight='bold')
ax1.tick_params(axis='x', rotation=45, labelsize=9)
ax1.tick_params(axis='y', rotation=0, labelsize=9)

# GRAPH 2: Performance Dashboard
ax2 = plt.subplot(1, 2, 2)

# Calculate metrics for each gesture
gesture_accuracies = []
gesture_precisions = []
gesture_counts = []

for i, gesture in enumerate(le.classes_):
    idx = y_test == i
    if sum(idx) > 0:
        # Accuracy
        gesture_acc = accuracy_score(y_test[idx], y_pred[idx])
        # Precision (true positives / predicted positives)
        true_positives = cm[i, i]
        predicted_positives = cm[:, i].sum()
        gesture_precision = true_positives / predicted_positives if predicted_positives > 0 else 0
    else:
        gesture_acc = 0
        gesture_precision = 0
    
    gesture_accuracies.append(gesture_acc)
    gesture_precisions.append(gesture_precision)
    gesture_counts.append(sum(idx))

# Create grouped bar chart
x_pos = np.arange(len(le.classes_))
width = 0.35

bars1 = ax2.bar(x_pos - width/2, gesture_accuracies, width, 
               label='Accuracy', color='lightgreen', edgecolor='black', alpha=0.8)
bars2 = ax2.bar(x_pos + width/2, gesture_precisions, width, 
               label='Precision', color='lightcoral', edgecolor='black', alpha=0.8)

ax2.set_xlabel('Hand Gestures', fontsize=13, fontweight='bold')
ax2.set_ylabel('Score', fontsize=13, fontweight='bold')
ax2.set_title('Gesture-wise Performance Metrics', fontsize=15, fontweight='bold')
ax2.set_xticks(x_pos)
ax2.set_xticklabels(le.classes_, rotation=45, ha='right', fontsize=9)
ax2.set_ylim([0, 1.1])
ax2.legend(loc='upper right', fontsize=11)
ax2.grid(True, alpha=0.3, axis='y')

# Add count labels above bars
for i, (acc_bar, pre_bar) in enumerate(zip(bars1, bars2)):
    count = gesture_counts[i]
    ax2.text(acc_bar.get_x() + acc_bar.get_width()/2, 1.05,
            f'n={count}', ha='center', va='bottom', fontsize=8, fontweight='bold')

# Add model info
model_info = f"""SVM Model Details:
Kernel: {svm_model.kernel}
C: {svm_model.C}
Gamma: {svm_model.gamma}
Support Vectors: {len(svm_model.support_vectors_)}"""
ax2.text(0.02, 0.98, model_info, transform=ax2.transAxes,
        fontsize=9, verticalalignment='top',
        bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.7))

plt.tight_layout()
plt.savefig('task4_hand_gesture_graphs.png', dpi=300, bbox_inches='tight')
plt.show()

print(f"✅ Task 4: 2 Graphs generated successfully!")
print(f"📊 Accuracy: {accuracy:.4f}")
print(f"🎯 Gestures: {len(gestures)} types")