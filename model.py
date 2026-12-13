"""
model.py
========
Deep Learning Model for Phishing URL Detection

This module implements a hybrid CNN-BiLSTM architecture for phishing detection.

ARCHITECTURE OVERVIEW:
======================

1. Embedding Layer
   - Converts integer-encoded characters/tokens into dense vectors
   - Learns semantic representations of URL components
   - Dimension: vocab_size x embedding_dim

2. Convolutional Layers (CNN)
   - Extract local patterns and features from URL sequences
   - Multiple filter sizes (3, 4, 5) capture n-gram patterns
   - Examples of patterns: "http", "login", "verify", special character sequences
   - Uses 1D convolution suitable for sequence data
   
3. Bidirectional LSTM Layers (BiLSTM)
   - Captures long-range dependencies in both directions
   - Forward LSTM: learns patterns from left to right
   - Backward LSTM: learns patterns from right to left
   - Understands context and sequential relationships in URLs
   
4. Dropout Layers
   - Prevents overfitting by randomly dropping neurons during training
   - Applied after CNN and LSTM layers
   
5. Dense Layers
   - Fully connected layers for final classification
   - ReLU activation for hidden layer
   - Sigmoid activation for binary output (phishing/legitimate)

WHY HYBRID CNN-BiLSTM?
======================

Advantages over traditional ML methods (Random Forest, SVM, Logistic Regression):

1. AUTOMATIC FEATURE LEARNING
   - Traditional ML: Requires manual feature engineering (URL length, special chars, etc.)
   - CNN-BiLSTM: Automatically learns relevant patterns from raw URL strings
   
2. SEQUENTIAL PATTERN RECOGNITION
   - Traditional ML: Treats features as independent
   - CNN: Captures local patterns (n-grams)
   - BiLSTM: Captures long-range dependencies and context
   
3. HIERARCHICAL FEATURE EXTRACTION
   - CNN extracts low-level patterns (character combinations)
   - BiLSTM extracts high-level patterns (sequential relationships)
   - Dense layers combine features for final decision
   
4. ROBUSTNESS TO UNSEEN PATTERNS
   - Traditional ML: Struggles with URLs not seen during training
   - Deep Learning: Generalizes better due to learned representations
   
5. HANDLES VARIABLE LENGTH INPUT
   - Embedding + Padding handles URLs of different lengths
   - LSTM naturally processes sequences of any length

HYBRID APPROACH BENEFITS:
=========================
- CNN: Fast parallel computation, captures local features
- BiLSTM: Captures sequential dependencies, understands context
- Together: Best of both worlds - local and global pattern recognition
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau


class PhishGuardModel:
    """
    Hybrid CNN-BiLSTM model for phishing URL detection.
    
    This architecture combines:
    - Convolutional layers for local feature extraction
    - Bidirectional LSTM for sequential pattern learning
    - Dense layers for final classification
    """
    
    def __init__(self, vocab_size, max_length, embedding_dim=128):
        """
        Initialize model parameters.
        
        Args:
            vocab_size: Size of the vocabulary (number of unique characters/tokens)
            max_length: Maximum sequence length
            embedding_dim: Dimension of embedding vectors
        """
        self.vocab_size = vocab_size
        self.max_length = max_length
        self.embedding_dim = embedding_dim
        self.model = None
        
    def build_model(self):
        """
        Build the hybrid CNN-BiLSTM architecture.
        
        Returns:
            keras.Model: Compiled model ready for training
        """
        # Input layer
        input_layer = layers.Input(shape=(self.max_length,), dtype='int32', name='url_input')
        
        # Embedding layer - converts integers to dense vectors
        # Each character/token is represented as a learned embedding_dim-dimensional vector
        embedding = layers.Embedding(
            input_dim=self.vocab_size + 1,  # +1 for padding token
            output_dim=self.embedding_dim,
            input_length=self.max_length,
            name='embedding'
        )(input_layer)
        
        # Dropout for embedding layer
        embedding = layers.Dropout(0.2, name='embedding_dropout')(embedding)
        
        # ============================================
        # CONVOLUTIONAL BRANCH
        # ============================================
        # Multiple CNN filters with different kernel sizes to capture various n-gram patterns
        # This is similar to feature extraction in computer vision but for sequences
        
        # Conv1D with kernel size 3 - captures trigrams (3-character patterns)
        conv1 = layers.Conv1D(
            filters=128,
            kernel_size=3,
            activation='relu',
            padding='same',
            name='conv1d_3'
        )(embedding)
        conv1 = layers.MaxPooling1D(pool_size=2, name='maxpool_3')(conv1)
        
        # Conv1D with kernel size 4 - captures 4-character patterns
        conv2 = layers.Conv1D(
            filters=128,
            kernel_size=4,
            activation='relu',
            padding='same',
            name='conv1d_4'
        )(embedding)
        conv2 = layers.MaxPooling1D(pool_size=2, name='maxpool_4')(conv2)
        
        # Conv1D with kernel size 5 - captures 5-character patterns
        conv3 = layers.Conv1D(
            filters=128,
            kernel_size=5,
            activation='relu',
            padding='same',
            name='conv1d_5'
        )(embedding)
        conv3 = layers.MaxPooling1D(pool_size=2, name='maxpool_5')(conv3)
        
        # Concatenate all conv outputs - combines features from different n-gram sizes
        conv_concat = layers.Concatenate(name='conv_concat')([conv1, conv2, conv3])
        conv_concat = layers.Dropout(0.3, name='conv_dropout')(conv_concat)
        
        # ============================================
        # BIDIRECTIONAL LSTM BRANCH
        # ============================================
        # BiLSTM processes the sequence in both forward and backward directions
        # This helps understand context better than unidirectional LSTM
        
        # First BiLSTM layer with return sequences (for stacking)
        bilstm1 = layers.Bidirectional(
            layers.LSTM(64, return_sequences=True, name='lstm1'),
            name='bidirectional_lstm1'
        )(conv_concat)
        bilstm1 = layers.Dropout(0.3, name='bilstm1_dropout')(bilstm1)
        
        # Second BiLSTM layer without return sequences (final output)
        bilstm2 = layers.Bidirectional(
            layers.LSTM(32, return_sequences=False, name='lstm2'),
            name='bidirectional_lstm2'
        )(bilstm1)
        bilstm2 = layers.Dropout(0.3, name='bilstm2_dropout')(bilstm2)
        
        # ============================================
        # DENSE LAYERS FOR CLASSIFICATION
        # ============================================
        # Fully connected layers to combine learned features
        
        dense1 = layers.Dense(64, activation='relu', name='dense1')(bilstm2)
        dense1 = layers.Dropout(0.4, name='dense1_dropout')(dense1)
        
        dense2 = layers.Dense(32, activation='relu', name='dense2')(dense1)
        dense2 = layers.Dropout(0.4, name='dense2_dropout')(dense2)
        
        # Output layer - binary classification (phishing or legitimate)
        # Sigmoid activation outputs probability between 0 and 1
        output = layers.Dense(1, activation='sigmoid', name='output')(dense2)
        
        # Create model
        model = models.Model(inputs=input_layer, outputs=output, name='PhishGuard_CNN_BiLSTM')
        
        # Compile model with appropriate loss and metrics
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='binary_crossentropy',  # Binary classification loss
            metrics=[
                'accuracy',
                keras.metrics.Precision(name='precision'),
                keras.metrics.Recall(name='recall'),
                keras.metrics.AUC(name='auc')
            ]
        )
        
        self.model = model
        return model
    
    def get_callbacks(self, model_path='best_model.keras'):
        """
        Get training callbacks for model optimization.
        
        Args:
            model_path: Path to save the best model
            
        Returns:
            list: List of Keras callbacks
        """
        callbacks = [
            # Early stopping - stops training if validation loss doesn't improve
            EarlyStopping(
                monitor='val_loss',
                patience=5,
                restore_best_weights=True,
                verbose=1
            ),
            
            # Model checkpoint - saves the best model during training
            ModelCheckpoint(
                filepath=model_path,
                monitor='val_accuracy',
                save_best_only=True,
                verbose=1
            ),
            
            # Reduce learning rate on plateau - reduces LR when learning stagnates
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=3,
                min_lr=0.00001,
                verbose=1
            )
        ]
        
        return callbacks
    
    def summary(self):
        """Print model architecture summary."""
        if self.model is None:
            raise ValueError("Model not built yet. Call build_model() first.")
        return self.model.summary()
    
    def save_model(self, filepath='phishguard_model.keras'):
        """Save the trained model."""
        if self.model is None:
            raise ValueError("Model not built yet.")
        self.model.save(filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath='phishguard_model.keras'):
        """Load a trained model from disk."""
        self.model = keras.models.load_model(filepath)
        print(f"Model loaded from {filepath}")
        return self.model


def create_simple_model(vocab_size, max_length, embedding_dim=64):
    """
    Create a simpler baseline model for comparison.
    
    This is a basic LSTM model without the CNN component.
    Useful for comparing performance with the hybrid architecture.
    
    Args:
        vocab_size: Size of vocabulary
        max_length: Maximum sequence length
        embedding_dim: Embedding dimension
        
    Returns:
        keras.Model: Compiled simple LSTM model
    """
    model = models.Sequential([
        layers.Embedding(vocab_size + 1, embedding_dim, input_length=max_length),
        layers.Dropout(0.2),
        layers.Bidirectional(layers.LSTM(64, return_sequences=True)),
        layers.Dropout(0.3),
        layers.Bidirectional(layers.LSTM(32)),
        layers.Dropout(0.3),
        layers.Dense(32, activation='relu'),
        layers.Dropout(0.4),
        layers.Dense(1, activation='sigmoid')
    ], name='Simple_BiLSTM')
    
    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy', keras.metrics.Precision(), keras.metrics.Recall()]
    )
    
    return model


if __name__ == '__main__':
    # Demo: Build and display model architecture
    print("Building PhishGuard CNN-BiLSTM Model...")
    
    # Example parameters
    vocab_size = 100
    max_length = 200
    embedding_dim = 128
    
    # Create model
    phishguard = PhishGuardModel(vocab_size, max_length, embedding_dim)
    model = phishguard.build_model()
    
    # Display architecture
    print("\n" + "="*60)
    print("MODEL ARCHITECTURE")
    print("="*60)
    phishguard.summary()
    
    print("\n" + "="*60)
    print("MODEL COMPARISON: CNN-BiLSTM vs Traditional ML")
    print("="*60)
    print("""
Traditional ML (Random Forest, SVM):
- Requires manual feature engineering
- Limited ability to capture sequential patterns
- Cannot learn hierarchical representations
- Fixed feature set

CNN-BiLSTM Deep Learning:
- Automatic feature learning from raw URLs
- Captures both local (CNN) and sequential (BiLSTM) patterns
- Hierarchical feature extraction
- Adapts to new patterns through training
- Better generalization to unseen URLs
    """)
