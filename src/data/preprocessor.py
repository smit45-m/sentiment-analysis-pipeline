"""
Text Preprocessing module for Sentiment Analysis.
Handles text cleaning, tokenization, and sequence padding.
"""
import re
import json
import time
import numpy as np
import pandas as pd
from collections import Counter
from typing import Dict, List, Tuple, Optional

class TextPreprocessor:
    def __init__(self):
        # Special tokens
        self.PAD_TOKEN = "<PAD>"
        self.UNK_TOKEN = "<UNK>"
        self.vocab = {}
        self.reverse_vocab = {}
        
    def clean_text(self, text: str) -> str:
        """
        Cleans the input text by lowercasing, removing HTML, and keeping alphanumeric chars.
        """
        # Convert to lowercase
        text = str(text).lower()
        # Remove HTML tags
        text = re.sub(r'<[^>]+>', ' ', text)
        # Remove special characters and punctuation (keep alphanumeric and spaces)
        text = re.sub(r'[^a-z0-9\s]', '', text)
        # Strip extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        return text

    def build_vocabulary(self, texts: List[str], max_vocab_size: int = 20000) -> Dict[str, int]:
        """
        Builds a vocabulary mapping from words to integer indices.
        """
        word_counts = Counter()
        for text in texts:
            words = text.split()
            word_counts.update(words)
            
        # Keep only the top 'max_vocab_size' most common words
        most_common = word_counts.most_common(max_vocab_size - 2) # -2 for PAD and UNK
        
        # Initialize vocab with special tokens
        self.vocab = {self.PAD_TOKEN: 0, self.UNK_TOKEN: 1}
        
        for idx, (word, _) in enumerate(most_common, start=2):
            self.vocab[word] = idx
            
        self.reverse_vocab = {v: k for k, v in self.vocab.items()}
        return self.vocab
        
    def text_to_sequence(self, text: str, max_length: int = 256) -> List[int]:
        """
        Converts a cleaned text string into a padded sequence of integer indices.
        """
        words = text.split()
        # Convert words to indices, use UNK token if word is not in vocab
        seq = [self.vocab.get(word, self.vocab[self.UNK_TOKEN]) for word in words]
        
        # Truncate or pad sequence
        if len(seq) > max_length:
            seq = seq[:max_length]
        else:
            seq = seq + [self.vocab[self.PAD_TOKEN]] * (max_length - len(seq))
            
        return seq

    def preprocess_dataset(self, df: pd.DataFrame, max_vocab_size: int = 20000, 
                           max_length: int = 256, build_vocab: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        """
        Full pipeline to preprocess a dataset.
        """
        # Clean texts
        cleaned_texts = df['review'].apply(self.clean_text).tolist()
        
        if build_vocab:
            self.build_vocabulary(cleaned_texts, max_vocab_size)
            
        # Convert to sequences
        sequences = [self.text_to_sequence(text, max_length) for text in cleaned_texts]
        
        X = np.array(sequences)
        y = df['sentiment'].values if 'sentiment' in df else np.zeros(len(df))
        
        return X, y

    def save_vocab(self, filepath: str) -> None:
        """Saves the vocabulary to a JSON file."""
        with open(filepath, 'w') as f:
            json.dump(self.vocab, f)
            
    def load_vocab(self, filepath: str) -> None:
        """Loads the vocabulary from a JSON file."""
        with open(filepath, 'r') as f:
            self.vocab = json.load(f)
        self.reverse_vocab = {v: k for k, v in self.vocab.items()}

    def benchmark_throughput(self, n_samples: int = 10000) -> None:
        """
        Measures and prints the processing speed (reviews/minute).
        """
        dummy_texts = ["This is a sample movie review just for benchmarking." for _ in range(n_samples)]
        df = pd.DataFrame({"review": dummy_texts})
        
        start_time = time.time()
        self.preprocess_dataset(df, build_vocab=True)
        end_time = time.time()
        
        duration = end_time - start_time
        reviews_per_min = (n_samples / duration) * 60 if duration > 0 else 0
        
        print(f"Processed {n_samples} reviews in {duration:.2f} seconds.")
        print(f"Throughput: {reviews_per_min:.0f} reviews/minute.")
