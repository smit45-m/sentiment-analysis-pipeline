"""
Configuration file for the 3-Class Sentiment Analysis & Opinion Mining Pipeline.
Supports Multi-Class Classification: Negative (0), Neutral (1), Positive (2).
"""
from dataclasses import dataclass, field
from typing import Dict
import torch

@dataclass
class Config:
    # Model Architecture Hyperparameters
    VOCAB_SIZE: int = 25000        # Expanded vocabulary size
    EMBEDDING_DIM: int = 256       # Dense embedding dimension
    HIDDEN_DIM: int = 128          # Bidirectional LSTM hidden units
    NUM_LAYERS: int = 2            # Stacked recurrent layers
    DROPOUT: float = 0.3           # Dropout rate for regularization
    MAX_SEQ_LENGTH: int = 256      # Sequence token length
    NUM_CLASSES: int = 3           # 3-Class Sentiment: 0=Negative, 1=Neutral, 2=Positive
    
    # Training Hyperparameters
    BATCH_SIZE: int = 64           # Batch size for DataLoader
    LEARNING_RATE: float = 0.001   # AdamW learning rate
    NUM_EPOCHS: int = 10           # Max epochs with early stopping
    
    # Class Label Mappings
    LABEL_TO_ID: Dict[str, int] = field(default_factory=lambda: {
        "Negative": 0,
        "Neutral": 1,
        "Positive": 2
    })
    ID_TO_LABEL: Dict[int, str] = field(default_factory=lambda: {
        0: "Negative",
        1: "Neutral",
        2: "Positive"
    })
    
    # File Paths
    MODEL_SAVE_PATH: str = "models/bilstm_sentiment.pt"
    VOCAB_SAVE_PATH: str = "models/vocab.json"
    METRICS_SAVE_PATH: str = "models/metrics.json"
    PLOTS_DIR: str = "plots"
    DATA_DIR: str = "data"
    
    # Device Configuration
    DEVICE: torch.device = torch.device(
        "cuda" if torch.cuda.is_available() 
        else "mps" if torch.backends.mps.is_available() 
        else "cpu"
    )
    
    SEED: int = 42

config = Config()
