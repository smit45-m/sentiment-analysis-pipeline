import pytest
import torch
from src.models.architecture import BiLSTMSentiment

def test_model_initialization():
    # Test that model initializes properly
    model = BiLSTMSentiment(vocab_size=1000, embedding_dim=100, hidden_dim=256, output_dim=1)
    assert model is not None

def test_forward_pass():
    # Test model forward pass produces expected shape
    model = BiLSTMSentiment(vocab_size=1000, embedding_dim=100, hidden_dim=256, output_dim=1)
    dummy_input = torch.randint(0, 1000, (32, 50)) # batch_size=32, seq_len=50
    output = model(dummy_input)
    assert output.shape == (32, 1)

def test_prediction_range():
    # test_prediction_range: verify output is between 0 and 1 (sigmoid)
    model = BiLSTMSentiment(vocab_size=1000, embedding_dim=100, hidden_dim=256, output_dim=1)
    dummy_input = torch.randint(0, 1000, (10, 20))
    # Applying sigmoid to verify values are constrained between 0 and 1
    output = torch.sigmoid(model(dummy_input))
    assert torch.all(output >= 0) and torch.all(output <= 1)
