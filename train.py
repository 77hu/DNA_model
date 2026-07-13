import os
import argparse
import random
import logging
import time
import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix, roc_auc_score
from sklearn.utils import class_weight
from sklearn.preprocessing import label_binarize

from dataset import DNADataset
from model import GeneExpressionModel

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True

def compute_metrics(y_true, y_pred, y_probs=None):
    acc = accuracy_score(y_true, y_pred)
    f1_macro = f1_score(y_true, y_pred, average='macro')
    f1_weighted = f1_score(y_true, y_pred, average='weighted')
    
    auc = 0.0
    if y_probs is not None:
        try:
            # Binarize labels for multi-class AUC
            y_true_bin = label_binarize(y_true, classes=[0, 1, 2])
            if y_true_bin.shape[1] == 3:
                auc = roc_auc_score(y_true_bin, y_probs, multi_class='ovr', average='macro')
        except Exception:
            pass # AUC might fail if not all classes are present
            
    return acc, f1_macro, f1_weighted, auc

def train(args):
    set_seed(args.seed)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")

    # Create directories
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Datasets
    logger.info(f"Loading data for temperature {args.temperature}...")
    train_dataset = DNADataset(args.fasta, args.classes_dir, args.temperature, split='train', seed=args.seed)
    val_dataset = DNADataset(args.fasta, args.classes_dir, args.temperature, split='val', seed=args.seed)
    test_dataset = DNADataset(args.fasta, args.classes_dir, args.temperature, split='test', seed=args.seed)
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0) # num_workers=0 for windows stability
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    
    # Class Weights (Smoothed)
    labels = [s[1] for s in train_dataset.samples]
    class_weights = class_weight.compute_class_weight('balanced', classes=np.unique(labels), y=labels)
    # Smooth the weights: sqrt or log to make them less aggressive
    class_weights = np.sqrt(class_weights) 
    class_weights = torch.tensor(class_weights, dtype=torch.float32).to(device)
    logger.info(f"Class weights (Smoothed): {class_weights}")
    
    # Model
    model = GeneExpressionModel(num_classes=3)
    
    if args.pretrained_path:
        if os.path.exists(args.pretrained_path):
            logger.info(f"Loading pretrained backbone from {args.pretrained_path}")
            pretrained_dict = torch.load(args.pretrained_path)
            model_dict = model.state_dict()
            
            # Filter compatible keys
            pretrained_dict = {k: v for k, v in pretrained_dict.items() if k in model_dict and v.shape == model_dict[k].shape}
            
            # Update and load
            model_dict.update(pretrained_dict)
            model.load_state_dict(model_dict)
            logger.info(f"Loaded {len(pretrained_dict)} layers from pretrained model.")
        else:
            logger.warning(f"Pretrained path {args.pretrained_path} not found!")
            
    model.to(device)
    
    # Optimizer & Loss
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    
    # Scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)
    
    # Training Loop
    best_val_loss = float('inf')
    patience_counter = 0
    history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}
    
    logger.info("Starting training...")
    for epoch in range(args.epochs):
        model.train()
        train_loss = 0.0
        train_preds = []
        train_targets = []
        
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            
            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * batch_x.size(0)
            train_preds.extend(torch.argmax(outputs, dim=1).cpu().numpy())
            train_targets.extend(batch_y.cpu().numpy())
            
        train_loss /= len(train_dataset)
        train_acc, train_f1_macro, train_f1_weighted, _ = compute_metrics(train_targets, train_preds)
        
        # Validation
        model.eval()
        val_loss = 0.0
        val_preds = []
        val_targets = []
        val_probs = []
        
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                outputs = model(batch_x)
                loss = criterion(outputs, batch_y)
                
                probs = torch.softmax(outputs, dim=1)
                
                val_loss += loss.item() * batch_x.size(0)
                val_preds.extend(torch.argmax(outputs, dim=1).cpu().numpy())
                val_targets.extend(batch_y.cpu().numpy())
                val_probs.extend(probs.cpu().numpy())
                
        val_loss /= len(val_dataset)
        val_acc, val_f1_macro, val_f1_weighted, val_auc = compute_metrics(val_targets, val_preds, val_probs)
        
        # Scheduling
        scheduler.step(val_loss)
        
        logger.info(f"Epoch {epoch+1}/{args.epochs} | Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} F1(Macro): {val_f1_macro:.4f} F1(Weighted): {val_f1_weighted:.4f} AUC: {val_auc:.4f}")
        
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)
        
        # Checkpoint & Early Stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), os.path.join(args.output_dir, f'best_model_{args.temperature}.pth'))
            logger.info("New best model saved.")
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                logger.info("Early stopping triggered.")
                break
                
    # Final Evaluation on Test Set
    logger.info("Evaluating on Test Set...")
    model.load_state_dict(torch.load(os.path.join(args.output_dir, f'best_model_{args.temperature}.pth')))
    model.eval()
    
    test_preds = []
    test_targets = []
    
    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            outputs = model(batch_x)
            test_preds.extend(torch.argmax(outputs, dim=1).cpu().numpy())
            test_targets.extend(batch_y.cpu().numpy())
            
    # Report
    print("\n" + "="*50)
    print(f"Classification Report for Temperature {args.temperature}°C")
    print("="*50)
    print(classification_report(test_targets, test_preds, target_names=['Down', 'Unchanged', 'Up']))
    print("Confusion Matrix:")
    print(confusion_matrix(test_targets, test_preds))
    print("="*50)
    
    # Save history
    with open(os.path.join(args.output_dir, f'history_{args.temperature}.json'), 'w') as f:
        json.dump(history, f)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train Gene Expression Classifier')
    parser.add_argument('--temperature', type=str, required=True, help='Temperature class (e.g., 27)')
    parser.add_argument('--fasta', type=str, default=r"c:\Users\36331\Desktop\DNA\TAIR10_chr_all.fas_upstream_2000_ingene_500_downstream_2000.fas")
    parser.add_argument('--classes_dir', type=str, default=r"c:\Users\36331\Desktop\DNA\classes_data")
    parser.add_argument('--output_dir', type=str, default=r".\results")
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--weight_decay', type=float, default=1e-4) # Added weight decay
    parser.add_argument('--patience', type=int, default=5)
    parser.add_argument('--pretrained_path', type=str, default=None, help='Path to pretrained backbone weights')
    
    args = parser.parse_args()
    train(args)
