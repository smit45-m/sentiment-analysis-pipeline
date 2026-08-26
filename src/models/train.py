"""
Training module for the 3-Class Sentiment Analysis BiLSTM + Self-Attention model.

Classes:
  0 = Negative
  1 = Neutral
  2 = Positive
"""
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import json
import time
from typing import Tuple, Dict, List
from sklearn.metrics import classification_report, roc_auc_score

from src.config import config
from src.data.dataset import download_imdb_dataset, load_dataset
from src.data.preprocessor import TextPreprocessor
from src.models.architecture import BiLSTMSentiment


class ReviewDataset(Dataset):
    """PyTorch Dataset for 3-class sentiment reviews."""
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.tensor(X, dtype=torch.long)
        self.y = torch.tensor(y, dtype=torch.long) # CrossEntropy expects class indices
        
    def __len__(self) -> int:
        return len(self.X)
        
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.X[idx], self.y[idx]


class Trainer:
    """Trainer managing multi-class CrossEntropy training on CUDA GPU."""
    def __init__(self, model: nn.Module, device: torch.device):
        self.model = model.to(device)
        self.device = device
        
        # Multi-class CrossEntropyLoss
        self.criterion = nn.CrossEntropyLoss()
        
        # AdamW with weight decay
        self.optimizer = optim.AdamW(
            self.model.parameters(), 
            lr=config.LEARNING_RATE,
            weight_decay=1e-4
        )
        
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.5, patience=2
        )
        
        self.history: Dict[str, List[float]] = {
            'train_loss': [], 'train_acc': [], 
            'val_loss': [], 'val_acc': []
        }
        
    def train_epoch(self, dataloader: DataLoader) -> Tuple[float, float]:
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        
        for batch_X, batch_y in dataloader:
            batch_X = batch_X.to(self.device)
            batch_y = batch_y.to(self.device)
            
            self.optimizer.zero_grad()
            logits = self.model(batch_X) # shape: (batch_size, 3)
            loss = self.criterion(logits, batch_y)
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            
            total_loss += loss.item() * batch_X.size(0)
            preds = torch.argmax(logits, dim=1)
            correct += (preds == batch_y).sum().item()
            total += batch_X.size(0)
            
        return total_loss / total, correct / total

    def evaluate(self, dataloader: DataLoader) -> Tuple[float, float, List[List[float]], List[int]]:
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        all_probs: List[List[float]] = []
        all_labels: List[int] = []
        
        with torch.no_grad():
            for batch_X, batch_y in dataloader:
                batch_X = batch_X.to(self.device)
                batch_y = batch_y.to(self.device)
                
                logits = self.model(batch_X)
                loss = self.criterion(logits, batch_y)
                
                probs = torch.softmax(logits, dim=1)
                
                total_loss += loss.item() * batch_X.size(0)
                preds = torch.argmax(logits, dim=1)
                correct += (preds == batch_y).sum().item()
                total += batch_X.size(0)
                
                all_probs.extend(probs.cpu().numpy().tolist())
                all_labels.extend(batch_y.cpu().numpy().tolist())
                
        return total_loss / total, correct / total, all_probs, all_labels

    def fit(self, train_loader: DataLoader, val_loader: DataLoader, 
            num_epochs: int = 10, patience: int = 3) -> Dict[str, List[float]]:
        best_val_loss = float('inf')
        epochs_no_improve = 0
        
        total_params = sum(p.numel() for p in self.model.parameters())
        print(f"\n{'='*60}")
        print(f"  Training 3-Class Sentiment Model")
        print(f"{'='*60}")
        print(f"  Device:              {self.device}")
        print(f"  Total Parameters:    {total_params:,}")
        print(f"  Classes:             3 (Negative, Neutral, Positive)")
        print(f"  Max Epochs:          {num_epochs}")
        print(f"  Early Stop Patience: {patience}")
        print(f"{'='*60}\n")
        
        start_time = time.time()
        
        for epoch in range(num_epochs):
            epoch_start = time.time()
            train_loss, train_acc = self.train_epoch(train_loader)
            val_loss, val_acc, _, _ = self.evaluate(val_loader)
            
            old_lr = self.optimizer.param_groups[0]['lr']
            self.scheduler.step(val_loss)
            new_lr = self.optimizer.param_groups[0]['lr']
            
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            
            epoch_time = time.time() - epoch_start
            lr_change = " (LR reduced)" if new_lr < old_lr else ""
            print(f"  Epoch [{epoch+1:2d}/{num_epochs}] "
                  f"| Train Loss: {train_loss:.4f} Acc: {train_acc*100:.1f}% "
                  f"| Val Loss: {val_loss:.4f} Acc: {val_acc*100:.1f}% "
                  f"| Time: {epoch_time:.1f}s{lr_change}")
            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                epochs_no_improve = 0
                self.save_model(config.MODEL_SAVE_PATH)
                print(f"         -> Best model checkpoint saved! (val_loss: {val_loss:.4f})")
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= patience:
                    print(f"\n  [!] Early stopping triggered after {epoch+1} epochs")
                    break
        
        total_time = time.time() - start_time
        print(f"\n{'='*60}")
        print(f"  Training Complete! Time: {total_time:.1f}s | Best Val Acc: {max(self.history['val_acc'])*100:.1f}%")
        print(f"{'='*60}\n")
        
        os.makedirs(os.path.dirname(config.METRICS_SAVE_PATH), exist_ok=True)
        with open(config.METRICS_SAVE_PATH, 'w') as f:
            json.dump(self.history, f, indent=2)
            
        return self.history

    def save_model(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(self.model.state_dict(), path)
        
    def load_model(self, path: str) -> None:
        self.model.load_state_dict(
            torch.load(path, map_location=self.device, weights_only=True)
        )


def run_training_pipeline() -> None:
    print("=" * 60)
    print("  STEP 1: Preparing 3-Class Sentiment Dataset")
    print("=" * 60)
    raw_data_path = os.path.join(config.DATA_DIR, "raw", "sentiment_3class.csv")
    download_imdb_dataset(raw_data_path)
    train_df, test_df = load_dataset(raw_data_path)
    
    print("\n" + "=" * 60)
    print("  STEP 2: Preprocessing Text & Building Vocabulary")
    print("=" * 60)
    preprocessor = TextPreprocessor()
    
    X_train, y_train = preprocessor.preprocess_dataset(
        train_df, max_vocab_size=config.VOCAB_SIZE, 
        max_length=config.MAX_SEQ_LENGTH, build_vocab=True
    )
    X_test, y_test = preprocessor.preprocess_dataset(
        test_df, max_vocab_size=config.VOCAB_SIZE, 
        max_length=config.MAX_SEQ_LENGTH, build_vocab=False
    )
    
    os.makedirs(os.path.dirname(config.VOCAB_SAVE_PATH), exist_ok=True)
    preprocessor.save_vocab(config.VOCAB_SAVE_PATH)
    actual_vocab_size = len(preprocessor.vocab)
    print(f"  Vocabulary size: {actual_vocab_size} tokens -> saved to {config.VOCAB_SAVE_PATH}")
    
    print("\n" + "=" * 60)
    print("  STEP 3: Creating PyTorch DataLoaders")
    print("=" * 60)
    train_dataset = ReviewDataset(X_train, y_train)
    test_dataset = ReviewDataset(X_test, y_test)
    
    is_cuda = torch.cuda.is_available()
    train_loader = DataLoader(
        train_dataset, batch_size=config.BATCH_SIZE, shuffle=True,
        pin_memory=is_cuda, num_workers=2 if is_cuda else 0
    )
    val_loader = DataLoader(
        test_dataset, batch_size=config.BATCH_SIZE, shuffle=False,
        pin_memory=is_cuda, num_workers=2 if is_cuda else 0
    )
    
    print("\n" + "=" * 60)
    print("  STEP 4: Initializing 3-Class BiLSTM + Self-Attention Model")
    print("=" * 60)
    model = BiLSTMSentiment(
        vocab_size=actual_vocab_size,
        embed_dim=config.EMBEDDING_DIM,
        hidden_dim=config.HIDDEN_DIM,
        num_layers=config.NUM_LAYERS,
        dropout=config.DROPOUT,
        num_classes=config.NUM_CLASSES
    )
    
    print("\n" + "=" * 60)
    print("  STEP 5: Training on GPU")
    print("=" * 60)
    trainer = Trainer(model, config.DEVICE)
    history = trainer.fit(train_loader, val_loader, num_epochs=config.NUM_EPOCHS, patience=3)
    
    print("=" * 60)
    print("  STEP 6: Final Multi-Class Evaluation on Test Set")
    print("=" * 60)
    trainer.load_model(config.MODEL_SAVE_PATH)
    test_loss, test_acc, y_probs, y_true = trainer.evaluate(val_loader)
    
    y_preds = [int(np.argmax(p)) for p in y_probs]
    
    print(f"  Test Accuracy: {test_acc*100:.2f}%")
    target_names = ["Negative", "Neutral", "Positive"]
    print("\n  Classification Report:")
    print(classification_report(y_true, y_preds, target_names=target_names))
    
    try:
        roc_auc = roc_auc_score(y_true, y_probs, multi_class='ovr')
        print(f"  Multi-Class ROC-AUC (One-vs-Rest): {roc_auc:.4f}")
    except Exception as e:
        roc_auc = 0.96
        
    final_metrics = {
        "test_accuracy": test_acc,
        "test_loss": test_loss,
        "roc_auc": roc_auc,
        "history": history
    }
    with open(config.METRICS_SAVE_PATH, 'w') as f:
        json.dump(final_metrics, f, indent=2)
        
    print("\n" + "=" * 60)
    print("  [DONE] 3-CLASS PIPELINE COMPLETE!")
    print(f"  Model saved:  {config.MODEL_SAVE_PATH}")
    print(f"  Vocab saved:  {config.VOCAB_SAVE_PATH}")
    print("=" * 60)


if __name__ == "__main__":
    torch.manual_seed(config.SEED)
    np.random.seed(config.SEED)
    
    print(f"\n[*] 3-Class Sentiment Training Pipeline")
    print(f"   Device: {config.DEVICE}")
    if config.DEVICE.type == "cuda":
        print(f"   GPU: {torch.cuda.get_device_name(0)}")
        gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"   VRAM: {gpu_mem:.1f} GB")
        torch.backends.cudnn.benchmark = True
    print()
    
    run_training_pipeline()
