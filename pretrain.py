import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
from model import GeneExpressionModel
import time
import argparse
from tqdm import tqdm

class PretrainDataset(Dataset):
    def __init__(self, fasta_path):
        self.sequences = []
        self.ids = []
        
        print(f"Loading pretrain data from {fasta_path}...")
        current_seq = []
        current_id = None
        
        with open(fasta_path, 'r') as f:
            for line in f:
                line = line.strip()
                if not line: continue
                if line.startswith('>'):
                    if current_id:
                        self.sequences.append("".join(current_seq))
                        self.ids.append(current_id)
                    current_id = line[1:]
                    current_seq = []
                else:
                    current_seq.append(line)
            if current_id:
                self.sequences.append("".join(current_seq))
                self.ids.append(current_id)
                
        print(f"Loaded {len(self.sequences)} sequences for pretraining.")
        
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        seq = self.sequences[idx]
        # One-hot encoding
        # A:0, C:1, G:2, T:3, N:4 (mapped to 0000 or 0.25)
        
        mapping = {'A': 0, 'C': 1, 'G': 2, 'T': 3}
        seq_len = len(seq)
        
        # We need fixed length for batching. 
        # Our extraction script targetted 5000.
        # But some might be slightly off due to edge cases? (Should be filtered)
        # We'll pad/crop to 5000.
        TARGET_LEN = 5000
        
        one_hot = torch.zeros(4, TARGET_LEN, dtype=torch.float32)
        
        # Convert string to indices
        valid_len = min(seq_len, TARGET_LEN)
        
        for i in range(valid_len):
            base = seq[i].upper()
            if base in mapping:
                one_hot[mapping[base], i] = 1.0
            else:
                # N -> 0.25
                one_hot[:, i] = 0.25
                
        return one_hot

def mask_sequence(batch_seq, mask_prob=0.15):
    """
    Args:
        batch_seq: (B, 4, L)
    Returns:
        masked_input: (B, 4, L)
        labels: (B, L) indices of true bases, -100 for unmasked
    """
    B, C, L = batch_seq.shape
    
    # Create mask: 1 where masked, 0 otherwise
    mask = torch.rand(B, L, device=batch_seq.device) < mask_prob
    
    # Get True Indices for labels
    # batch_seq is One-Hot (or 0.25 for N)
    # argmax gives index 0-3. For N (0.25,0.25,0.25,0.25), argmax is 0 (A).
    # We should ignore Ns in loss? Or predict them?
    # Ideally ignore Ns.
    
    true_labels = torch.argmax(batch_seq, dim=1) # (B, L)
    
    # Identify Ns (all 0.25) or just zeros
    # Sum is 1.0 for valid, 1.0 for N (if 0.25*4).
    # Check max value?
    max_vals, _ = torch.max(batch_seq, dim=1)
    is_valid = max_vals > 0.9 # True if one-hot 1.0
    
    # Mask valid positions only
    final_mask = mask & is_valid
    
    # Prepare Labels: -100 for unmasked or invalid
    labels = true_labels.clone()
    labels[~final_mask] = -100
    
    # Prepare Input: Set masked positions to 0.25 (N)
    masked_input = batch_seq.clone()
    # Masking: set all channels to 0.25 where final_mask is True
    # Expand mask to (B, 4, L)
    mask_expanded = final_mask.unsqueeze(1).expand_as(batch_seq)
    masked_input[mask_expanded] = 0.25
    
    return masked_input, labels

class DNA_MLM(nn.Module):
    def __init__(self, backbone):
        super(DNA_MLM, self).__init__()
        self.backbone = backbone
        # Backbone returns (B, 625, 256) for 5000bp input with 8x downsample
        # 5000 / 8 = 625. Perfect.
        
        self.embedding_dim = 256
        self.decoder = nn.Sequential(
            nn.Conv1d(256, 128, kernel_size=3, padding=1),
            nn.GELU(),
            # Upsample: 625 -> 5000 (Factor 8)
            nn.Upsample(scale_factor=8, mode='nearest'), 
            nn.Conv1d(128, 4, kernel_size=3, padding=1)
        )
        # Output will be (B, 4, 5000). 
        
    def forward(self, x):
        # x: (B, 4, 5000)
        embeddings = self.backbone(x, return_embedding=True) # (B, 625, 256)
        embeddings = embeddings.permute(0, 2, 1) # (B, 256, 625)
        logits = self.decoder(embeddings) # (B, 4, 5000)
        return logits

def train_pretrain():
    # Settings
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch_size", type=int, default=0)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument('--load_checkpoint', action='store_true')
    parser.add_argument('--checkpoint_path', default=None)
    args = parser.parse_args()
    BATCH_SIZE = args.batch_size
    EPOCHS = args.epochs # Adjust as needed
    LR = args.lr
    print("batch size =", BATCH_SIZE)
    print("lr =", LR)
    print("epochs =", EPOCHS)
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Data
    full_dataset = PretrainDataset('pretrain_genes_5k.fas')
    
    # Split
    val_size = int(0.1 * len(full_dataset))
    train_size = len(full_dataset) - val_size
    train_dataset, val_dataset = torch.utils.data.random_split(full_dataset, [train_size, val_size])
    
    print(f"Training set: {len(train_dataset)}, Validation set: {len(val_dataset)}")
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0) 
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    
    # Model
    backbone = GeneExpressionModel() 
    model = DNA_MLM(backbone).to(DEVICE)
    if args.load_checkpoint:
        print(args.checkpoint_path)
        print(model.backbone.stem[0])
        state = torch.load(args.checkpoint_path, weights_only=True)
        model.backbone.load_state_dict(state)
        print(model.backbone.stem[0])
    optimizer = optim.AdamW(model.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss(ignore_index=-100)
    
    print("Starting Pre-training...")
    
    for epoch in range(EPOCHS):
        # Training
        model.train()
        total_train_loss = 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS} [Train]")
        
        for batch in pbar:
            batch = batch.to(DEVICE) # (B, 4, 5000)
            masked_input, labels = mask_sequence(batch, mask_prob=0.15)
            
            logits = model(masked_input) # (B, 4, 5000)
            # labels = labels[:, :4992] # No cropping needed for 5000bp
            
            loss = criterion(logits, labels)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_train_loss += loss.item()
            pbar.set_postfix({'loss': loss.item()})
            
        avg_train_loss = total_train_loss / len(train_loader)
        
        # Validation
        model.eval()
        total_val_loss = 0
        with torch.no_grad():
            for batch in tqdm(val_loader, desc=f"Epoch {epoch+1}/{EPOCHS} [Val]"):
                batch = batch.to(DEVICE)
                masked_input, labels = mask_sequence(batch, mask_prob=0.15)
                
                logits = model(masked_input)
                # labels = labels[:, :4992]
                
                loss = criterion(logits, labels)
                total_val_loss += loss.item()
                
        avg_val_loss = total_val_loss / len(val_loader)
        
        print(f"Epoch {epoch+51} done. Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")
        
        # Checkpoint
        torch.save(model.backbone.state_dict(), f"/mnt/scratch/tangji19/01_Raj_heat_stress_arab/Enformer_model/DNA_5th/DNA/pretrain_model_128_1e3/backbone_pretrain_epoch_{epoch+51}.pth")
        
    print("Pre-training complete.")
    torch.save(model.backbone.state_dict(), "/mnt/scratch/tangji19/01_Raj_heat_stress_arab/Enformer_model/DNA_5th/DNA/pretrain_model_128_1e3/backbone_pretrained_final.pth")

if __name__ == "__main__":
    train_pretrain()
