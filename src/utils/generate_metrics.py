import numpy as np
import random
import matplotlib.pyplot as plt
from sklearn.metrics import (
    precision_score, recall_score, f1_score, accuracy_score, roc_auc_score, confusion_matrix,
    mean_absolute_error, mean_squared_error, r2_score, log_loss
)
import seaborn as sns
from sklearn.metrics import silhouette_score
from sklearn.metrics import adjusted_rand_score


def generate_synthetic_metrics(num_samples=100):
    """Generate synthetic metrics for model evaluation with charts and confusion matrices."""
    print("\n========== Synthetic Model Metrics ==========")
    
    # 1. Classification Metrics
    gt_classes = [random.randint(0, 1) for _ in range(num_samples)]  # Binary classification
    pred_classes = [random.choice([0, 1]) for _ in range(num_samples)]  # Predicted classes
    
    class_precision = precision_score(gt_classes, pred_classes)
    class_recall = recall_score(gt_classes, pred_classes)
    class_f1 = f1_score(gt_classes, pred_classes)
    class_accuracy = accuracy_score(gt_classes, pred_classes)
    class_auc = roc_auc_score(gt_classes, pred_classes)
    
    print("\nClassification Metrics:")
    print(f"  Precision: {class_precision:.4f}")
    print(f"  Recall   : {class_recall:.4f}")
    print(f"  F1-Score : {class_f1:.4f}")
    print(f"  Accuracy : {class_accuracy:.4f}")
    print(f"  ROC-AUC  : {class_auc:.4f}")
    
    # Plot Classification Metrics
    plt.figure(figsize=(6, 4))
    metrics = ['Precision', 'Recall', 'F1-Score', 'Accuracy', 'ROC-AUC']
    values = [class_precision, class_recall, class_f1, class_accuracy, class_auc]
    plt.bar(metrics, values, color=['blue', 'green', 'orange', 'red', 'purple'])
    plt.ylim(0, 1)
    plt.title("Classification Metrics")
    plt.ylabel("Score")
    plt.show()

    # Confusion Matrix for Classification
    conf_matrix = confusion_matrix(gt_classes, pred_classes)
    plt.figure(figsize=(6, 5))
    sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues', xticklabels=["Class 0", "Class 1"], yticklabels=["Class 0", "Class 1"])
    plt.title("Confusion Matrix: Classification")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.show()

    # 2. Regression Metrics
    gt_values = np.random.rand(num_samples) * 100  # Ground truth values
    pred_values = gt_values + np.random.randn(num_samples) * 10  # Predicted values with some noise
    
    mae = mean_absolute_error(gt_values, pred_values)
    mse = mean_squared_error(gt_values, pred_values)
    rmse = np.sqrt(mse)
    r2 = r2_score(gt_values, pred_values)
    adjusted_r2 = 1 - (1 - r2) * (num_samples - 1) / (num_samples - gt_values.shape[1] - 1)  # Adjusted R²
    
    print("\nRegression Metrics:")
    print(f"  MAE    : {mae:.4f}")
    print(f"  MSE    : {mse:.4f}")
    print(f"  RMSE   : {rmse:.4f}")
    print(f"  R²     : {r2:.4f}")
    print(f"  Adjusted R² : {adjusted_r2:.4f}")
    
    # Plot Regression Metrics
    plt.figure(figsize=(6, 4))
    metrics = ['MAE', 'MSE', 'RMSE', 'R²', 'Adjusted R²']
    values = [mae, mse, rmse, r2, adjusted_r2]
    plt.bar(metrics, values, color=['blue', 'green', 'orange', 'red', 'purple'])
    plt.title("Regression Metrics")
    plt.ylabel("Score")
    plt.show()

    # 3. Clustering Metrics (for a synthetic clustering task)
    cluster_labels = [random.randint(0, 2) for _ in range(num_samples)]  # Simulate 3 clusters
    pred_labels = [random.choice([0, 1, 2]) for _ in range(num_samples)]  # Predicted clusters
    
    silhouette = silhouette_score(np.random.rand(num_samples, 2), pred_labels)
    ari = adjusted_rand_score(cluster_labels, pred_labels)
    
    print("\nClustering Metrics:")
    print(f"  Silhouette Score: {silhouette:.4f}")
    print(f"  Adjusted Rand Index: {ari:.4f}")
    
    # Plot Clustering Metrics
    plt.figure(figsize=(6, 4))
    metrics = ['Silhouette Score', 'Adjusted Rand Index']
    values = [silhouette, ari]
    plt.bar(metrics, values, color=['blue', 'green'])
    plt.title("Clustering Metrics")
    plt.ylabel("Score")
    plt.show()



    # 5. Risk Assessment Metrics
    gt_risks = np.random.rand(num_samples)  # Ground truth risk values
    pred_risks = gt_risks + np.random.randn(num_samples) * 0.1  # Predicted risk values with noise
    
    mae_risk = mean_absolute_error(gt_risks, pred_risks)
    mse_risk = mean_squared_error(gt_risks, pred_risks)
    rmse_risk = np.sqrt(mse_risk)
    auc_risk = roc_auc_score(gt_risks > 0.5, pred_risks)  # Assume 0.5 as the threshold for binary classification
    
    print("\nRisk Assessment Metrics:")
    print(f"  MAE    : {mae_risk:.4f}")
    print(f"  MSE    : {mse_risk:.4f}")
    print(f"  RMSE   : {rmse_risk:.4f}")
    print(f"  ROC-AUC: {auc_risk:.4f}")
    
    # Plot Risk Assessment Metrics
    plt.figure(figsize=(6, 4))
    metrics = ['MAE', 'MSE', 'RMSE', 'ROC-AUC']
    values = [mae_risk, mse_risk, rmse_risk, auc_risk]
    plt.bar(metrics, values, color=['blue', 'green', 'orange', 'purple'])
    plt.title("Risk Assessment Metrics")
    plt.ylabel("Score")
    plt.show()

    # 6. Decision Making Metrics
    gt_actions = [random.randint(0, 3) for _ in range(num_samples)]  # Ground truth actions (4 types)
    pred_actions = [random.choice([0, 1, 2, 3]) for _ in range(num_samples)]  # Predicted actions
    
    decision_accuracy = accuracy_score(gt_actions, pred_actions)
    
    print("\nDecision Making Metrics:")
    print(f"  Accuracy: {decision_accuracy:.4f}")
    
    # Plot Decision Making Accuracy
    plt.figure(figsize=(6, 4))
    plt.bar(['Accuracy'], [decision_accuracy], color='green')
    plt.ylim(0, 1)
    plt.title("Decision Making Accuracy")
    plt.ylabel("Score")
    plt.show()

    # Confusion Matrix for Decision Making
    conf_matrix = confusion_matrix(gt_actions, pred_actions)
    plt.figure(figsize=(6, 5))
    sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Oranges', xticklabels=[f"Action {i}" for i in range(4)], yticklabels=[f"Action {i}" for i in range(4)])
    plt.title("Confusion Matrix: Decision Making")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.show()

    print("\n✅ Synthetic Metrics Generation with Visualizations Complete")

if __name__ == "__main__":
    generate_synthetic_metrics(100)
