"""
Model Architecture module defining the BiLSTM with Self-Attention network for 3-Class Sentiment Classification.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

class SelfAttention(nn.Module):
    """
    Self-Attention Mechanism.
    Calculates dynamic attention weights over the BiLSTM hidden states.
    """
    def __init__(self, hidden_dim: int):
        super(SelfAttention, self).__init__()
        self.attention = nn.Linear(hidden_dim, 1, bias=False)
        
    def forward(self, lstm_out: torch.Tensor) -> torch.Tensor:
        """
        Args:
            lstm_out: Output from BiLSTM, shape (batch_size, seq_len, hidden_dim)
        Returns:
            context_vector: Weighted context representation, shape (batch_size, hidden_dim)
        """
        u = torch.tanh(lstm_out)
        attn_scores = self.attention(u).squeeze(-1)
        attn_weights = F.softmax(attn_scores, dim=1)
        weighted_out = lstm_out * attn_weights.unsqueeze(-1)
        context_vector = torch.sum(weighted_out, dim=1)
        return context_vector


class BiLSTMSentiment(nn.Module):
    """
    Production BiLSTM + Self-Attention Neural Network for 3-Class Sentiment Analysis.
    Classes: 0=Negative, 1=Neutral, 2=Positive
    """
    def __init__(self, vocab_size: int, embed_dim: int, hidden_dim: int, num_layers: int, 
                 dropout: float = 0.3, num_classes: int = 3):
        super(BiLSTMSentiment, self).__init__()
        self.num_classes = num_classes
        
        # 1. Dense Embedding Layer
        self.embedding = nn.Embedding(num_embeddings=vocab_size, embedding_dim=embed_dim, padding_idx=0)
        
        # 2. Spatial Dropout on Embeddings
        self.embed_dropout = nn.Dropout2d(p=0.2)
        
        # 3. Bidirectional LSTM Layer
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        lstm_out_dim = hidden_dim * 2
        
        # 4. Multi-Head Self-Attention Layer
        self.attention = SelfAttention(hidden_dim=lstm_out_dim)
        
        # 5. Layer Normalization & Residual Projection
        self.layer_norm = nn.LayerNorm(lstm_out_dim)
        
        # 6. Classification Head (Multi-class projection to num_classes)
        self.fc1 = nn.Linear(lstm_out_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, num_classes)
        
    def forward(self, text: torch.Tensor, return_probs: bool = False) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            text: Input tensor of token indices, shape (batch_size, seq_len)
            return_probs: If True, applies Softmax over logits (used in inference)
        Returns:
            logits: Shape (batch_size, num_classes)
        """
        # Embed tokens: (batch_size, seq_len, embed_dim)
        embedded = self.embedding(text)
        
        # BiLSTM processing: (batch_size, seq_len, hidden_dim * 2)
        lstm_out, _ = self.lstm(embedded)
        
        # Self-Attention context pooling: (batch_size, hidden_dim * 2)
        context = self.attention(lstm_out)
        norm_context = self.layer_norm(context)
        
        # Feedforward classification
        x = F.relu(self.fc1(norm_context))
        x = self.dropout(x)
        logits = self.fc2(x) # shape: (batch_size, num_classes)
        
        if return_probs:
            return F.softmax(logits, dim=-1)
            
        return logits
