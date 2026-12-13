"""
preprocess.py
=============
Data preprocessing module for URL phishing detection.

This module handles:
- URL tokenization (character-level and token-level)
- Feature extraction from URLs
- Data padding and encoding
- Train/test split preparation

Character-level tokenization is preferred for URLs because:
1. URLs have diverse structures unlike natural language
2. Character sequences capture suspicious patterns (e.g., multiple hyphens, random strings)
3. More robust to unseen domain names and parameters
"""

import re
import string
import numpy as np
import pandas as pd
from urllib.parse import urlparse
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.model_selection import train_test_split
import pickle


class URLPreprocessor:
    """
    Preprocessor for URL data to prepare it for deep learning models.
    
    Converts URLs into sequences of characters/tokens that can be fed
    into neural networks (CNN-BiLSTM).
    """
    
    def __init__(self, max_length=200, char_level=True, max_features=100):
        """
        Initialize the preprocessor.
        
        Args:
            max_length: Maximum sequence length (URLs longer will be truncated)
            char_level: If True, tokenize at character level; else word level
            max_features: Maximum vocabulary size
        """
        self.max_length = max_length
        self.char_level = char_level
        self.max_features = max_features
        self.tokenizer = None
        
    def extract_url_features(self, url):
        """
        Extract manual features from URL (optional enhancement).
        
        These features can complement the deep learning model:
        - URL length
        - Number of special characters
        - Presence of IP address
        - Number of subdomains
        - etc.
        
        Returns:
            dict: Dictionary of extracted features
        """
        features = {}
        
        try:
            parsed = urlparse(url)
            
            # Basic features
            features['url_length'] = len(url)
            features['domain_length'] = len(parsed.netloc)
            features['path_length'] = len(parsed.path)
            
            # Special characters count
            features['num_dots'] = url.count('.')
            features['num_hyphens'] = url.count('-')
            features['num_underscores'] = url.count('_')
            features['num_slashes'] = url.count('/')
            features['num_question_marks'] = url.count('?')
            features['num_equal_signs'] = url.count('=')
            features['num_at_symbols'] = url.count('@')
            features['num_ampersands'] = url.count('&')
            
            # Check for IP address
            ip_pattern = r'\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}'
            features['has_ip'] = 1 if re.search(ip_pattern, parsed.netloc) else 0
            
            # Number of subdomains
            features['num_subdomains'] = len(parsed.netloc.split('.')) - 2
            
            # Check for suspicious keywords
            suspicious_keywords = ['login', 'verify', 'account', 'update', 'secure', 
                                 'banking', 'confirm', 'password', 'signin']
            features['has_suspicious_keyword'] = 1 if any(kw in url.lower() for kw in suspicious_keywords) else 0
            
            # Check for HTTPS
            features['is_https'] = 1 if parsed.scheme == 'https' else 0
            
        except Exception as e:
            print(f"Error extracting features from {url}: {e}")
            # Return default features on error
            features = {k: 0 for k in ['url_length', 'domain_length', 'path_length',
                                       'num_dots', 'num_hyphens', 'num_underscores',
                                       'num_slashes', 'num_question_marks', 'num_equal_signs',
                                       'num_at_symbols', 'num_ampersands', 'has_ip',
                                       'num_subdomains', 'has_suspicious_keyword', 'is_https']}
        
        return features
    
    def clean_url(self, url):
        """
        Clean and normalize URL for processing.
        
        Args:
            url: Raw URL string
            
        Returns:
            str: Cleaned URL
        """
        # Remove whitespace
        url = url.strip()
        
        # Convert to lowercase for consistency
        url = url.lower()
        
        # Remove http:// or https:// prefix (optional - preserves protocol info if kept)
        # url = re.sub(r'^https?://', '', url)
        
        return url
    
    def tokenize_urls(self, urls):
        """
        Tokenize URLs into sequences of integers.
        
        For character-level: each character is mapped to an integer
        For word-level: each token (separated by special chars) is mapped to an integer
        
        Args:
            urls: List of URL strings
            
        Returns:
            np.array: Padded sequences of integers
        """
        # Clean URLs
        cleaned_urls = [self.clean_url(url) for url in urls]
        
        # Initialize tokenizer if not already done
        if self.tokenizer is None:
            self.tokenizer = Tokenizer(
                num_words=self.max_features,
                char_level=self.char_level,
                oov_token='<OOV>'
            )
            self.tokenizer.fit_on_texts(cleaned_urls)
        
        # Convert URLs to sequences
        sequences = self.tokenizer.texts_to_sequences(cleaned_urls)
        
        # Pad sequences to uniform length
        padded_sequences = pad_sequences(
            sequences,
            maxlen=self.max_length,
            padding='post',
            truncating='post'
        )
        
        return padded_sequences
    
    def prepare_data(self, df, url_column='url', label_column='label', test_size=0.2, random_state=42):
        """
        Prepare training and testing data from a DataFrame.
        
        Args:
            df: DataFrame containing URLs and labels
            url_column: Name of column containing URLs
            label_column: Name of column containing labels (0=legitimate, 1=phishing)
            test_size: Fraction of data to use for testing
            random_state: Random seed for reproducibility
            
        Returns:
            tuple: (X_train, X_test, y_train, y_test)
        """
        # Extract URLs and labels
        urls = df[url_column].values
        labels = df[label_column].values
        
        # Tokenize URLs
        X = self.tokenize_urls(urls)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, labels,
            test_size=test_size,
            random_state=random_state,
            stratify=labels  # Maintain class distribution
        )
        
        print(f"Training samples: {len(X_train)}")
        print(f"Testing samples: {len(X_test)}")
        print(f"Vocabulary size: {len(self.tokenizer.word_index)}")
        print(f"Sequence length: {self.max_length}")
        
        return X_train, X_test, y_train, y_test
    
    def save_tokenizer(self, filepath='tokenizer.pkl'):
        """Save the fitted tokenizer to disk."""
        with open(filepath, 'wb') as f:
            pickle.dump(self.tokenizer, f)
        print(f"Tokenizer saved to {filepath}")
    
    def load_tokenizer(self, filepath='tokenizer.pkl'):
        """Load a fitted tokenizer from disk."""
        with open(filepath, 'rb') as f:
            self.tokenizer = pickle.load(f)
        print(f"Tokenizer loaded from {filepath}")
    
    def preprocess_single_url(self, url):
        """
        Preprocess a single URL for prediction.
        
        Args:
            url: Single URL string
            
        Returns:
            np.array: Padded sequence ready for model prediction
        """
        if self.tokenizer is None:
            raise ValueError("Tokenizer not fitted. Train the model first or load a saved tokenizer.")
        
        cleaned_url = self.clean_url(url)
        sequence = self.tokenizer.texts_to_sequences([cleaned_url])
        padded_sequence = pad_sequences(
            sequence,
            maxlen=self.max_length,
            padding='post',
            truncating='post'
        )
        
        return padded_sequence


def load_dataset(filepath, url_column='url', label_column='label'):
    """
    Load URL dataset from CSV file.
    
    Expected format:
    - CSV file with at least two columns: URL and label
    - Label: 0 for legitimate, 1 for phishing
    
    Args:
        filepath: Path to CSV file
        url_column: Name of URL column
        label_column: Name of label column
        
    Returns:
        pd.DataFrame: Loaded dataset
    """
    df = pd.read_csv(filepath)
    
    # Ensure required columns exist
    if url_column not in df.columns or label_column not in df.columns:
        raise ValueError(f"Dataset must contain '{url_column}' and '{label_column}' columns")
    
    # Drop missing values
    df = df.dropna(subset=[url_column, label_column])
    
    # Convert labels to binary (0/1)
    df[label_column] = df[label_column].astype(int)
    
    print(f"Dataset loaded: {len(df)} samples")
    print(f"Class distribution:\n{df[label_column].value_counts()}")
    
    return df


def create_sample_dataset(output_path='sample_urls.csv', n_samples=1000):
    """
    Create a sample dataset for demonstration purposes.
    
    In production, replace this with real data from PhishTank, Kaggle, etc.
    
    Args:
        output_path: Path to save the sample dataset
        n_samples: Number of samples to generate
    """
    # Sample legitimate URLs
    legitimate_urls = [
        'https://www.google.com',
        'https://www.github.com',
        'https://www.stackoverflow.com',
        'https://www.amazon.com',
        'https://www.wikipedia.org',
        'https://www.microsoft.com',
        'https://www.apple.com',
        'https://www.facebook.com',
        'https://www.twitter.com',
        'https://www.linkedin.com',
    ]
    
    # Sample phishing-like URLs (simulated patterns)
    phishing_urls = [
        'http://paypal-secure-login.com/verify-account',
        'https://amaz0n-account-update.net/signin',
        'http://192.168.1.1/banking/login',
        'https://microsoft-security-alert.xyz/confirm',
        'http://google-verify-account.tk/password',
        'https://apple-id-locked.ml/unlock',
        'http://facebook-security-check.ga/verify',
        'https://bank-of-america-secure.cf/login',
        'http://paypal.account-verification.com',
        'https://netflix-payment-update.gq/billing',
    ]
    
    # Generate dataset
    data = []
    for _ in range(n_samples // 2):
        # Add legitimate URL with variations
        url = np.random.choice(legitimate_urls)
        data.append({'url': url, 'label': 0})
        
        # Add phishing URL with variations
        url = np.random.choice(phishing_urls)
        data.append({'url': url, 'label': 1})
    
    df = pd.DataFrame(data)
    df = df.sample(frac=1).reset_index(drop=True)  # Shuffle
    df.to_csv(output_path, index=False)
    
    print(f"Sample dataset created: {output_path}")
    return df


if __name__ == '__main__':
    # Demo: Create sample dataset and preprocess
    print("Creating sample dataset...")
    df = create_sample_dataset('sample_urls.csv', n_samples=1000)
    
    print("\nPreprocessing data...")
    preprocessor = URLPreprocessor(max_length=200, char_level=True, max_features=100)
    X_train, X_test, y_train, y_test = preprocessor.prepare_data(df)
    
    print(f"\nTraining data shape: {X_train.shape}")
    print(f"Testing data shape: {X_test.shape}")
    
    # Save tokenizer
    preprocessor.save_tokenizer('tokenizer.pkl')
