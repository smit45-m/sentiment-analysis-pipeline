"""
Visualization dashboard for evaluating the Sentiment Analysis model.
Generates performance reports and plots.
"""
import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix, roc_curve, auc, 
    precision_recall_curve, average_precision_score,
    classification_report
)

class EvaluationDashboard:
    """Generates evaluation plots and metrics for model analysis."""
    
    def __init__(self, y_true, y_pred=None, y_prob=None, history: dict = None, output_dir: str = "plots"):
        self.y_true = np.array(y_true)
        self.y_prob = np.array(y_prob) if y_prob is not None else None
        # Use provided y_pred or compute from y_prob
        if y_pred is not None:
            self.y_pred = np.array(y_pred)
        elif self.y_prob is not None:
            self.y_pred = (self.y_prob >= 0.5).astype(int)
        else:
            self.y_pred = np.zeros_like(self.y_true)
        self.history = history if history else {}
        self.output_dir = output_dir
        
        # Create output directory
        os.makedirs(self.output_dir, exist_ok=True)
        
        # Set visualization style
        sns.set_theme(style="darkgrid")
        self.palette = sns.color_palette("viridis")
        
    def plot_confusion_matrix(self):
        """Plots a heatmap of the confusion matrix."""
        cm = confusion_matrix(self.y_true, self.y_pred)
        # Calculate percentages
        cm_perc = cm / np.sum(cm)
        
        labels = [f"{v}\n({p:.1%})" for v, p in zip(cm.flatten(), cm_perc.flatten())]
        labels = np.asarray(labels).reshape(2,2)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=labels, fmt='', cmap="Blues", 
                    xticklabels=['Negative', 'Positive'], 
                    yticklabels=['Negative', 'Positive'])
        plt.title('Confusion Matrix', fontsize=16)
        plt.ylabel('True Label', fontsize=12)
        plt.xlabel('Predicted Label', fontsize=12)
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'confusion_matrix.png'), dpi=300)
        plt.close()

    def plot_roc_curve(self):
        """Plots the Receiver Operating Characteristic (ROC) curve."""
        fpr, tpr, _ = roc_curve(self.y_true, self.y_prob)
        roc_auc = auc(fpr, tpr)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.3f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate', fontsize=12)
        plt.ylabel('True Positive Rate', fontsize=12)
        plt.title('Receiver Operating Characteristic', fontsize=16)
        plt.legend(loc="lower right")
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'roc_curve.png'), dpi=300)
        plt.close()

    def plot_precision_recall_curve(self):
        """Plots the Precision-Recall curve."""
        precision, recall, _ = precision_recall_curve(self.y_true, self.y_prob)
        ap_score = average_precision_score(self.y_true, self.y_prob)
        
        plt.figure(figsize=(8, 6))
        plt.plot(recall, precision, color='purple', lw=2, label=f'PR curve (AP = {ap_score:.3f})')
        plt.xlabel('Recall', fontsize=12)
        plt.ylabel('Precision', fontsize=12)
        plt.title('Precision-Recall Curve', fontsize=16)
        plt.legend(loc="lower left")
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'pr_curve.png'), dpi=300)
        plt.close()

    def plot_training_history(self):
        """Plots training and validation loss & accuracy over epochs."""
        if not self.history or 'train_loss' not in self.history:
            print("No training history available to plot.")
            return
            
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        epochs = range(1, len(self.history['train_loss']) + 1)
        
        # Loss plot
        ax1.plot(epochs, self.history['train_loss'], 'b-', label='Training Loss')
        ax1.plot(epochs, self.history['val_loss'], 'r--', label='Validation Loss')
        ax1.set_title('Training and Validation Loss', fontsize=14)
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.legend()
        
        # Accuracy plot
        ax2.plot(epochs, self.history['train_acc'], 'b-', label='Training Accuracy')
        ax2.plot(epochs, self.history['val_acc'], 'r--', label='Validation Accuracy')
        ax2.set_title('Training and Validation Accuracy', fontsize=14)
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy')
        ax2.legend()
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'training_history.png'), dpi=300)
        plt.close()

    def plot_classification_report(self):
        """Plots a horizontal bar chart of precision, recall, and f1-score."""
        report = classification_report(self.y_true, self.y_pred, target_names=['Negative', 'Positive'], output_dict=True)
        
        # Extract metrics for classes
        metrics = []
        for label in ['Negative', 'Positive']:
            metrics.append({
                'Class': label,
                'Precision': report[label]['precision'],
                'Recall': report[label]['recall'],
                'F1-Score': report[label]['f1-score']
            })
            
        df = pd.DataFrame(metrics).set_index('Class')
        
        ax = df.plot(kind='barh', figsize=(10, 4), colormap='viridis')
        ax.set_title('Classification Metrics by Class', fontsize=16)
        ax.set_xlabel('Score')
        # Place legend outside
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'classification_report.png'), dpi=300)
        plt.close()

    def plot_confidence_distribution(self):
        """Plots the histogram of prediction confidence scores."""
        confidences = np.where(self.y_pred == 1, self.y_prob, 1 - self.y_prob)
        
        plt.figure(figsize=(8, 6))
        sns.histplot(confidences, bins=20, kde=True, color='teal')
        plt.title('Prediction Confidence Distribution', fontsize=16)
        plt.xlabel('Confidence Score', fontsize=12)
        plt.ylabel('Count', fontsize=12)
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'confidence_dist.png'), dpi=300)
        plt.close()

    def generate_full_report(self) -> dict:
        """Generates all plots and returns a summary metrics dictionary."""
        self.plot_confusion_matrix()
        self.plot_roc_curve()
        self.plot_precision_recall_curve()
        self.plot_training_history()
        self.plot_classification_report()
        self.plot_confidence_distribution()
        
        report = classification_report(self.y_true, self.y_pred, output_dict=True)
        return report

def generate_evaluation_report(y_true: np.ndarray, y_prob: np.ndarray, metrics_path: str = "models/metrics.json", output_dir: str = "plots"):
    """Standalone entry point to generate the report."""
    history = {}
    if os.path.exists(metrics_path):
        with open(metrics_path, 'r') as f:
            history = json.load(f)
            
    dashboard = EvaluationDashboard(y_true, y_prob, history, output_dir)
    report_dict = dashboard.generate_full_report()
    print(f"Evaluation report generated and plots saved to {output_dir}/")
    return report_dict
