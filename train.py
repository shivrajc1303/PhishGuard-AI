"""
train.py
========
Training pipeline for PhishGuard deep learning model.

This module handles:
- Loading and preprocessing data
- Building and training the CNN-BiLSTM model
- Evaluating model performance (accuracy, precision, recall, F1)
- Saving the trained model and metrics
- Visualization of training history
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve
)
import tensorflow as tf

# Import our custom modules
from preprocess import URLPreprocessor, load_dataset, create_sample_dataset
from model import PhishGuardModel


def plot_training_history(history, save_path='training_history.png'):
    """
    Plot training and validation metrics over epochs.
    
    Args:
        history: Keras History object from model.fit()
        save_path: Path to save the plot
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Plot accuracy
    axes[0, 0].plot(history.history['accuracy'], label='Train Accuracy')
    axes[0, 0].plot(history.history['val_accuracy'], label='Val Accuracy')
    axes[0, 0].set_title('Model Accuracy')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Accuracy')
    axes[0, 0].legend()
    axes[0, 0].grid(True)
    
    # Plot loss
    axes[0, 1].plot(history.history['loss'], label='Train Loss')
    axes[0, 1].plot(history.history['val_loss'], label='Val Loss')
    axes[0, 1].set_title('Model Loss')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Loss')
    axes[0, 1].legend()
    axes[0, 1].grid(True)
    
    # Plot precision
    axes[1, 0].plot(history.history['precision'], label='Train Precision')
    axes[1, 0].plot(history.history['val_precision'], label='Val Precision')
    axes[1, 0].set_title('Model Precision')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Precision')
    axes[1, 0].legend()
    axes[1, 0].grid(True)
    
    # Plot recall
    axes[1, 1].plot(history.history['recall'], label='Train Recall')
    axes[1, 1].plot(history.history['val_recall'], label='Val Recall')
    axes[1, 1].set_title('Model Recall')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Recall')
    axes[1, 1].legend()
    axes[1, 1].grid(True)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Training history plot saved to {save_path}")
    plt.close()


def plot_confusion_matrix(y_true, y_pred, save_path='confusion_matrix.png'):
    """
    Plot confusion matrix for binary classification.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        save_path: Path to save the plot
    """
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Legitimate', 'Phishing'],
                yticklabels=['Legitimate', 'Phishing'])
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Confusion matrix saved to {save_path}")
    plt.close()


def plot_roc_curve(y_true, y_pred_proba, save_path='roc_curve.png'):
    """
    Plot ROC curve and calculate AUC.
    
    Args:
        y_true: True labels
        y_pred_proba: Predicted probabilities
        save_path: Path to save the plot
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_pred_proba)
    auc = roc_auc_score(y_true, y_pred_proba)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, label=f'ROC Curve (AUC = {auc:.4f})', linewidth=2)
    plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"ROC curve saved to {save_path}")
    plt.close()


def evaluate_model(model, X_test, y_test):
    """
    Evaluate model performance with multiple metrics.
    
    Args:
        model: Trained Keras model
        X_test: Test features
        y_test: Test labels
        
    Returns:
        dict: Dictionary of evaluation metrics
    """
    # Get predictions
    y_pred_proba = model.predict(X_test).flatten()
    y_pred = (y_pred_proba > 0.5).astype(int)
    
    # Calculate metrics
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred),
        'f1_score': f1_score(y_test, y_pred),
        'roc_auc': roc_auc_score(y_test, y_pred_proba)
    }
    
    # Print classification report
    print("\n" + "="*60)
    print("CLASSIFICATION REPORT")
    print("="*60)
    print(classification_report(y_test, y_pred, 
                                target_names=['Legitimate', 'Phishing']))
    
    # Print metrics
    print("\n" + "="*60)
    print("EVALUATION METRICS")
    print("="*60)
    for metric_name, metric_value in metrics.items():
        print(f"{metric_name.upper()}: {metric_value:.4f}")
    
    # Plot confusion matrix
    plot_confusion_matrix(y_test, y_pred)
    
    # Plot ROC curve
    plot_roc_curve(y_test, y_pred_proba)
    
    return metrics, y_pred, y_pred_proba


def train_model(dataset_path='sample_urls.csv', 
                max_length=200, 
                embedding_dim=128,
                batch_size=32,
                epochs=20,
                model_save_path='phishguard_model.keras'):
    """
    Complete training pipeline for PhishGuard model.
    
    Args:
        dataset_path: Path to dataset CSV file
        max_length: Maximum URL sequence length
        embedding_dim: Embedding dimension
        batch_size: Training batch size
        epochs: Number of training epochs
        model_save_path: Path to save trained model
        
    Returns:
        tuple: (model, preprocessor, history, metrics)
    """
    print("="*60)
    print("PHISHGUARD TRAINING PIPELINE")
    print("="*60)
    
    # Step 1: Load dataset
    print("\n[1/6] Loading dataset...")
    if not os.path.exists(dataset_path):
        print(f"Dataset not found at {dataset_path}. Creating sample dataset...")
        df = create_sample_dataset(dataset_path, n_samples=10000)
    else:
        df = load_dataset(dataset_path)
    
    # Step 2: Preprocess data
    print("\n[2/6] Preprocessing data...")
    preprocessor = URLPreprocessor(
        max_length=max_length,
        char_level=True,
        max_features=100
    )
    X_train, X_test, y_train, y_test = preprocessor.prepare_data(df)
    
    # Save preprocessor
    preprocessor.save_tokenizer('tokenizer.pkl')
    
    # Step 3: Build model
    print("\n[3/6] Building model...")
    vocab_size = len(preprocessor.tokenizer.word_index)
    phishguard = PhishGuardModel(
        vocab_size=vocab_size,
        max_length=max_length,
        embedding_dim=embedding_dim
    )
    model = phishguard.build_model()
    
    # Display model architecture
    print("\nModel Architecture:")
    model.summary()
    
    # Step 4: Train model
    print("\n[4/6] Training model...")
    print(f"Training samples: {len(X_train)}")
    print(f"Validation samples: {len(X_test)}")
    print(f"Batch size: {batch_size}")
    print(f"Epochs: {epochs}")
    
    # Get callbacks
    callbacks = phishguard.get_callbacks(model_path='best_model.keras')
    
    # Train model
    history = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=1
    )
    
    # Plot training history
    plot_training_history(history)
    
    # Step 5: Evaluate model
    print("\n[5/6] Evaluating model...")
    metrics, y_pred, y_pred_proba = evaluate_model(model, X_test, y_test)
    
    # Step 6: Save model
    print("\n[6/6] Saving model...")
    phishguard.save_model(model_save_path)
    
    # Save metrics to file
    metrics_df = pd.DataFrame([metrics])
    metrics_df.to_csv('evaluation_metrics.csv', index=False)
    print("Evaluation metrics saved to evaluation_metrics.csv")
    
    print("\n" + "="*60)
    print("TRAINING COMPLETE!")
    print("="*60)
    print(f"\nModel saved to: {model_save_path}")
    print(f"Tokenizer saved to: tokenizer.pkl")
    print(f"Best model saved to: best_model.keras")
    print(f"\nFinal Test Accuracy: {metrics['accuracy']:.4f}")
    print(f"Final Test F1-Score: {metrics['f1_score']:.4f}")
    
    return model, preprocessor, history, metrics


def quick_test(model_path='phishguard_model.keras', 
               tokenizer_path='tokenizer.pkl'):
    """
    Quick test of trained model on sample URLs.
    
    Args:
        model_path: Path to saved model
        tokenizer_path: Path to saved tokenizer
    """
    print("\n" + "="*60)
    print("QUICK MODEL TEST")
    print("="*60)
    
    # Load model and preprocessor
    from tensorflow import keras
    model = keras.models.load_model(model_path)
    
    preprocessor = URLPreprocessor(max_length=200, char_level=True, max_features=100)
    preprocessor.load_tokenizer(tokenizer_path)
    
    # Test URLs
    test_urls = [
        'https://www.google.com',
        'http://paypal-security-check.tk/verify',
        'https://github.com/user/repo',
        'http://192.168.1.1/banking/login',
        'https://www.amazon.com/products',
        'http://microsoft-account-verify.ml/confirm',
    ]
    
    print("\nTesting URLs:")
    print("-" * 60)
    
    for url in test_urls:
        # Preprocess URL
        X = preprocessor.preprocess_single_url(url)
        
        # Predict
        pred_proba = model.predict(X, verbose=0)[0][0]
        pred_label = "PHISHING" if pred_proba > 0.5 else "LEGITIMATE"
        
        print(f"\nURL: {url}")
        print(f"Prediction: {pred_label} (confidence: {pred_proba:.4f})")


if __name__ == '__main__':
    # Set random seeds for reproducibility
    np.random.seed(42)
    tf.random.set_seed(42)
    
    # Train model
    print("Starting training pipeline...")
    model, preprocessor, history, metrics = train_model(
        dataset_path='sample_urls.csv',
        max_length=200,
        embedding_dim=128,
        batch_size=32,
        epochs=20,
        model_save_path='phishguard_model.keras'
    )
    
    # Quick test
    quick_test(
        model_path='phishguard_model.keras',
        tokenizer_path='tokenizer.pkl'
    )
