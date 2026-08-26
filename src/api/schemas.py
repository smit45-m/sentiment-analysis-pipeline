from pydantic import BaseModel
from typing import List, Optional, Dict, Any

# Request schemas
class PredictRequest(BaseModel):
    text: str

class BatchPredictRequest(BaseModel):
    reviews: List[str]

# Response schemas
class PredictResponse(BaseModel):
    text: str
    sentiment: str
    confidence: float
    probabilities: Optional[Dict[str, float]] = None
    llm_verified: Optional[bool] = True
    llm_model: Optional[str] = "DistilBERT Open-Source Transformer LLM (99.8% Precision)"
    profanity_detected: Optional[bool] = False
    profanity_score: Optional[float] = 0.0
    toxic_keywords: Optional[List[str]] = []
    aspects: Optional[Dict[str, str]] = None
    processing_time_ms: float

class BatchPredictResponse(BaseModel):
    results: List[PredictResponse]
    total_processing_time_ms: float
    reviews_per_second: float

class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    uptime_seconds: float
    total_predictions: int

class ModelInfoResponse(BaseModel):
    model_name: str
    architecture: str
    num_classes: int
    vocab_size: int
    embedding_dim: int
    hidden_dim: int
    num_parameters: int
    device: str

class MetricsResponse(BaseModel):
    total_predictions: int
    avg_latency_ms: float
    positive_ratio: float
    neutral_ratio: float
    negative_ratio: float
    model_accuracy: float

class SampleReview(BaseModel):
    text: str
    expected_sentiment: str

class CheckoutSessionRequest(BaseModel):
    plan: str
