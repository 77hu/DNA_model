
import os
import argparse
import random
import logging
import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix, roc_auc_score
from sklearn.utils import class_weight
from sklearn.preprocessing import label_binarize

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

def reverse_complement(seq_tensor):
    complement = seq_tensor[[3, 2, 1, 0], :]
    reverse = torch.flip(complement, dims=[1])
    return reverse

class BinaryDNADataset(Dataset):
    def __init__(self, fasta_path, classes_dir, temperature, task, split='train', seed=42, augment=False, balance=False):
        """
        task: 'UP' (Up vs NC) or 'DOWN' (Down vs NC)
        Labels: 0 for NC, 1 for Target (Up or Down)
        """
        self.augment = augment
        self.balance = balance
        self.samples = []
        self.sequences = {}
        
        # Load sequences
        logger.info(f"Loading sequences from {os.path.basename(fasta_path)}...")
        current_id = None
        current_seq = []
        
        with open(fasta_path, 'r') as f:
            for line in f:
                line = line.strip()
                if not line: continue
                if line.startswith('>'):
                    if current_id: self.sequences[current_id] = "".join(current_seq)
                    current_id = line[1:].split()[0]
                    current_seq = []
                else:
                    current_seq.append(line)
            if current_id: self.sequences[current_id] = "".join(current_seq)
        
        # Load labels
        logger.info(f"Loading labels for temperature {temperature}...")
        up_genes = set()
        down_genes = set()
        unchanged_genes = set()
        
        up_file = os.path.join(classes_dir, f'df_up_{temperature}_genes.txt')
        down_file = os.path.join(classes_dir, f'df_down_{temperature}_genes.txt')
        unchanged_file = os.path.join(classes_dir, 'df_none_expressed_genes.txt')
        
        if os.path.exists(up_file):
            with open(up_file, 'r') as f: up_genes = set(l.strip() for l in f if l.strip())
        if os.path.exists(down_file):
            with open(down_file, 'r') as f: down_genes = set(l.strip() for l in f if l.strip())
        if os.path.exists(unchanged_file):
            with open(unchanged_file, 'r') as f: unchanged_genes = set(l.strip() for l in f if l.strip())
            
        # Filter samples based on task
        all_samples = [] # (id, label) -> label 0: NC, 1: Target
        
        target_genes = up_genes if task == 'UP' else down_genes
        
        # Add Targets (Label 1)
        for gid in target_genes:
            if gid in self.sequences:
                all_samples.append((gid, 1))
                
        # Add NCs (Label 0)
        for gid in unchanged_genes:
            if gid in self.sequences:
                all_samples.append((gid, 0))
                
        # Shuffle and Split
        random.seed(seed)
        random.shuffle(all_samples)
        
        n = len(all_samples)
        train_end = int(n * 0.8)
        val_end = int(n * 0.9)
        
        if split == 'train':
            self.samples = all_samples[:train_end]
        elif split == 'val':
            self.samples = all_samples[train_end:val_end]
        else:
            self.samples = all_samples[val_end:]
            
        # --- Data Statistics (Pre-balance) ---
        n_pos_orig = sum(1 for s in self.samples if s[1] == 1)
        n_neg_orig = sum(1 for s in self.samples if s[1] == 0)
        logger.info(f"[{split.upper()}] Original Dist: Target(1)={n_pos_orig}, NC(0)={n_neg_orig}, Total={len(self.samples)}")

        # --- Balanced Sampling (Only for Train usually, but user asked for it in general or specifically for train) ---
        if self.balance:
            pos_samples = [s for s in self.samples if s[1] == 1]
            neg_samples = [s for s in self.samples if s[1] == 0]
            
            if len(pos_samples) > 0 and len(neg_samples) > 0:
                min_len = min(len(pos_samples), len(neg_samples))
                
                # Resample
                rng = random.Random(seed + (0 if split=='train' else 1))
                pos_balanced = rng.sample(pos_samples, min_len)
                neg_balanced = rng.sample(neg_samples, min_len)
                
                self.samples = pos_balanced + neg_balanced
                rng.shuffle(self.samples)
                
                logger.info(f"[{split.upper()}] BALANCED: Target(1)={len(pos_balanced)}, NC(0)={len(neg_balanced)}, Total={len(self.samples)}")
            else:
                logger.warning(f"[{split.upper()}] Cannot balance: One class has 0 samples.")

        
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        gene_id, label = self.samples[idx]
        seq = self.sequences[gene_id]
        
        mapping = {'A': 0, 'C': 1, 'G': 2, 'T': 3}
        TARGET_LEN = 5000
        one_hot = torch.zeros(4, TARGET_LEN, dtype=torch.float32)
        valid_len = min(len(seq), TARGET_LEN)
        
        for i in range(valid_len):
            base = seq[i].upper()
            if base in mapping:
                one_hot[mapping[base], i] = 1.0
            else:
                one_hot[:, i] = 0.25
                
        if self.augment and random.random() < 0.5:
            one_hot = reverse_complement(one_hot)
            
        return one_hot, label

def find_best_threshold(y_true, y_probs):
    best_threshold = 0.5
    best_f1 = 0.0
    
    thresholds = np.arange(0.1, 0.95, 0.05)
    for thresh in thresholds:
        y_pred = (y_probs >= thresh).astype(int)
        f1 = f1_score(y_true, y_pred, average='binary', zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = thresh
            
    return best_threshold, best_f1

def compute_metrics(y_true, y_pred, y_probs=None):
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average='binary', zero_division=0) 
    
    auc = 0.0
    if y_probs is not None:
        try:
            # y_probs should be prob of class 1 for AUC
            # If y_probs is (N, 2), we want column 1
            if len(y_probs.shape) > 1:
                prob_1 = y_probs[:, 1]
            else:
                prob_1 = y_probs
                
            auc = roc_auc_score(y_true, prob_1)
        except Exception:
            pass
    return acc, f1, auc

def train(args):
    set_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(args.output_dir, exist_ok=True)
    
    logger.info(f"Task: {args.task} vs NC for temperature {args.temperature}")
    
    # Dataset
    # Dataset
    # Balance ONLY the training set
    train_ds = BinaryDNADataset(args.fasta, args.classes_dir, args.temperature, args.task, 'train', args.seed, augment=True, balance=True)
    val_ds = BinaryDNADataset(args.fasta, args.classes_dir, args.temperature, args.task, 'val', args.seed, augment=False, balance=False)
    test_ds = BinaryDNADataset(args.fasta, args.classes_dir, args.temperature, args.task, 'test', args.seed, augment=False, balance=False)
    
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    
    # Using CrossEntropyLoss without weights (since data is balanced)
    # Model (2 outputs: [Score_NC, Score_Target])
    model = GeneExpressionModel(num_classes=2)
    
    # Load Pretrained
    if args.pretrained_path and os.path.exists(args.pretrained_path):
        logger.info(f"Loading pretrained backbone from {args.pretrained_path}")
        pretrained_dict = torch.load(args.pretrained_path, map_location=device)
        model_dict = model.state_dict()
        pretrained_dict = {k: v for k, v in pretrained_dict.items() if k in model_dict and v.shape == model_dict[k].shape}
        model_dict.update(pretrained_dict)
        model.load_state_dict(model_dict)
        
    # Freeze
    if args.freeze_backbone:
        for name, param in model.named_parameters():
            if 'stem' in name or 'tower' in name:
                param.requires_grad = False
                
    model.to(device)
    
    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), 
                           lr=args.lr, weight_decay=args.weight_decay)

    criterion = nn.CrossEntropyLoss()
    
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    
    best_auc = 0.0 # Use AUC for model selection in binary imbalanced
    best_f1_score = 0.0
    patience_counter = 0
    
    history = {'train_loss':[], 'val_loss':[], 'val_auc':[], 'val_f1':[]}
    
    logger.info("Starting training...")
    for epoch in range(args.epochs):
        model.train()
        train_loss = 0
        
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            out = model(bx)
            loss = criterion(out, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.item() * bx.size(0)
            
        train_loss /= len(train_ds)
        
        # Val
        model.eval()
        val_probs = []
        val_targets = []
        val_preds = []
        val_loss = 0
        
        with torch.no_grad():
            for bx, by in val_loader:
                bx, by = bx.to(device), by.to(device)
                out = model(bx)
                loss = criterion(out, by)
                val_loss += loss.item() * bx.size(0)
                
                prob = torch.softmax(out, dim=1)
                val_probs.extend(prob.cpu().numpy())
                val_preds.extend(torch.argmax(out, dim=1).cpu().numpy())
                val_targets.extend(by.cpu().numpy())
                
        val_loss /= len(val_ds)
        val_probs = np.array(val_probs)
        
        # Dynamic Thresholding on Validation
        # val_probs is (N, 2), we use column 1 for thresholding
        val_probs_1 = val_probs[:, 1]
        best_thresh, best_val_f1 = find_best_threshold(val_targets, val_probs_1)
        
        # Apply best threshold for metrics
        val_preds_dynamic = (val_probs_1 >= best_thresh).astype(int)
        acc, f1, auc = compute_metrics(val_targets, val_preds_dynamic, val_probs)
        
        scheduler.step()
        
        logger.info(f"Epoch {epoch+1} | Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} AUC: {auc:.4f} F1: {f1:.4f} (Thresh: {best_thresh:.2f})")
        
        history['val_auc'].append(auc)
        history['val_loss'].append(val_loss)
        
        # Save Best
        if f1 > best_f1_score:  # Use F1 for model selection or AUC? User emphasized F1/Performance. Let's stick to AUC or F1.
            # Usually AUC is more robust for early stopping, but F1 depends on threshold.
            # Let's save based on AUC as it's threshold independent, but we optimize threshold for final eval.
            best_f1_score = f1
            best_auc = auc
            patience_counter = 0
            torch.save(model.state_dict(), os.path.join(args.output_dir, f'best_model_{args.temperature}_{args.task}.pth'))
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                logger.info("Early stopping.")
                break
                
    # Final Test
    logger.info("Testing...")
    model.load_state_dict(torch.load(os.path.join(args.output_dir, f'best_model_{args.temperature}_{args.task}.pth')))
    model.eval()
    
    test_probs = []
    test_targets = []
    
    with torch.no_grad():
        for bx, by in test_loader:
            bx, by = bx.to(device), by.to(device)
            out = model(bx)
            prob = torch.softmax(out, dim=1)
            test_probs.extend(prob.cpu().numpy())
            test_targets.extend(by.cpu().numpy())
            
    test_probs = np.array(test_probs)
    test_probs_1 = test_probs[:, 1]
    
    # We should re-determine threshold on validation set for the BEST model, or user JUST the best threshold found during training?
    # Strictly speaking, we should find best threshold on VALIDATION set using the loaded best model.
    
    # Recalculate Validation Threshold on Best Model to be safe
    # (Simplified: User wants "adjust threshold based on training process". 
    #  Ideally we use the threshold that gave the best F1 on val set).
    # Since we saved model based on best F1/AUC, let's re-eval Val to get threshold.
    
    # Re-run val to find threshold (omitted for speed, assumption: last best_thresh is close enough or we can search on test? NO, search on val).
    # Correct way: Search on Validation again.
    val_probs_final = []
    val_targets_final = []
    with torch.no_grad():
        for bx, by in val_loader:
            bx = bx.to(device)
            out = model(bx)
            prob = torch.softmax(out, dim=1)
            val_probs_final.extend(prob.cpu().numpy())
            val_targets_final.extend(by.numpy())
            
    val_probs_final = np.array(val_probs_final)[:, 1]
    final_thresh, _ = find_best_threshold(val_targets_final, val_probs_final)
    logger.info(f"Optimal Threshold from Validation: {final_thresh:.2f}")
    
    # Apply to Test
    test_preds = (test_probs_1 >= final_thresh).astype(int)
    
    acc, f1, auc = compute_metrics(test_targets, test_preds, test_probs)
    
    print("\n" + "="*50)
    print(f"Task: {args.task} vs NC ({args.temperature}°C)")
    print(f"Optimal Threshold: {final_thresh:.2f}")
    print(f"Test AUC: {auc:.4f}")
    print(f"Test F1: {f1:.4f}")
    print(f"Test Acc: {acc:.4f}")
    print("Confusion Matrix:")
    print(confusion_matrix(test_targets, test_preds))
    print(classification_report(test_targets, test_preds, target_names=['NC', args.task]))
    print("="*50)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--temperature', type=str, required=True)
    parser.add_argument('--task', type=str, required=True, choices=['UP', 'DOWN'])
    parser.add_argument('--fasta', type=str, default=r"TAIR10_chr_all.fas_upstream_2000_ingene_500_downstream_2000.fas")
    parser.add_argument('--classes_dir', type=str, default=r"classes_data")
    parser.add_argument('--output_dir', type=str, default=r".\binary_results")
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--lr', type=float, default=1e-5)
    parser.add_argument('--weight_decay', type=float, default=0.01)
    parser.add_argument('--patience', type=int, default=15)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--pretrained_path', type=str, default='backbone_pretrained_final.pth')
    parser.add_argument('--freeze_backbone', action='store_true', help='Keep false to fine-tune backbone')
    
    args = parser.parse_args()
    train(args)
