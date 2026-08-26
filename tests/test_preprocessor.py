import pytest
import time
from src.data.preprocessor import TextPreprocessor

def test_preprocessor_initialization():
    # Test that preprocessor initializes properly
    preprocessor = TextPreprocessor()
    assert preprocessor is not None

def test_text_cleaning():
    # Test basic cleaning functionalities
    preprocessor = TextPreprocessor()
    text = "This is an AWESOME movie!!! 123"
    cleaned = preprocessor.clean_text(text)
    assert "awesome" in cleaned
    assert "123" not in cleaned # Assuming numbers are removed

def test_throughput():
    # test_throughput: verify >5000 reviews/min (use timer)
    preprocessor = TextPreprocessor()
    reviews = ["This is a sample review to test the throughput of the preprocessor."] * 1000
    start_time = time.time()
    for review in reviews:
        preprocessor.clean_text(review)
    end_time = time.time()
    
    elapsed = end_time - start_time
    # Avoid division by zero in very fast environments
    if elapsed == 0:
        elapsed = 0.001
    reviews_per_min = (1000 / elapsed) * 60
    assert reviews_per_min > 5000
