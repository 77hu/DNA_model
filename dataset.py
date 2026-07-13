import os
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader

class DNADataset(Dataset):
    def __init__(self, fasta_file, classes_dir, temperature, split='train', split_ratios=(0.8, 0.1, 0.1), seed=42):
        """
        Args:
            fasta_file: Path to the FASTA file containing sequences.
            classes_dir: Directory containing class label files.
            temperature: The temperature to load data for (e.g., '27').
            split: 'train', 'val', or 'test'.
            split_ratios: Ratios for train, val, test splits.
            seed: Random seed for splitting.
        """
        self.split = split
        self.seq_len = 5000
        
        # Load sequences
        print(f"Loading sequences from {fasta_file}...")
        self.gene_seqs = self._load_fasta(fasta_file)
        
        # Load labels
        print(f"Loading labels for temperature {temperature}...")
        self.data = self._load_labels(classes_dir, temperature)
        
        # Filter data to ensure we have sequences for all genes
        self.data = [item for item in self.data if item[0] in self.gene_seqs]
        
        # Split data
        self._split_data(split_ratios, seed)
        
        print(f"Dataset ({split}): {len(self.samples)} samples")

    def _load_fasta(self, fasta_file):
        """Simple FASTA parser."""
        seqs = {}
        current_id = None
        current_seq = []
        
        with open(fasta_file, 'r') as f:
            for line in f:
                line = line.strip()
                if line.startswith('>'):
                    if current_id:
                        seqs[current_id] = ''.join(current_seq)
                    current_id = line[1:]
                    current_seq = []
                else:
                    current_seq.append(line)
            if current_id:
                seqs[current_id] = ''.join(current_seq)
        return seqs

    def _load_labels(self, classes_dir, temp):
        """Load gene IDs and assign labels: 0=down, 1=none, 2=up"""
        data = []
        
        # Mapping: down -> 0, none -> 1, up -> 2
        # 注意：这里我们重新映射一下，通常 0:down, 1:unchanged, 2:up 或者 0:unchanaged, 1:up, 2:down
        # 为了直观，设 0: Down-regulated, 1: Unchanged, 2: Up-regulated
        
        # Load Down
        down_file = os.path.join(classes_dir, f'df_down_{temp}_genes.txt')
        if os.path.exists(down_file):
            with open(down_file, 'r') as f:
                for line in f:
                    gene_id = line.strip()
                    if gene_id:
                        data.append((gene_id, 0))
        
        # Load Unchanged (None expressed) - This file is common for all temps?
        # Assuming df_none_expressed_genes.txt is the one.
        none_file = os.path.join(classes_dir, 'df_none_expressed_genes.txt')
        if os.path.exists(none_file):
            with open(none_file, 'r') as f:
                for line in f:
                    gene_id = line.strip()
                    if gene_id:
                        data.append((gene_id, 1))

        # Load Up
        up_file = os.path.join(classes_dir, f'df_up_{temp}_genes.txt')
        if os.path.exists(up_file):
            with open(up_file, 'r') as f:
                for line in f:
                    gene_id = line.strip()
                    if gene_id:
                        data.append((gene_id, 2))
                        
        return data

    def _split_data(self, ratios, seed):
        np.random.seed(seed)
        np.random.shuffle(self.data)
        
        n = len(self.data)
        train_end = int(n * ratios[0])
        val_end = int(n * (ratios[0] + ratios[1]))
        
        if self.split == 'train':
            self.samples = self.data[:train_end]
        elif self.split == 'val':
            self.samples = self.data[train_end:val_end]
        else:
            self.samples = self.data[val_end:]

    def _one_hot_encode(self, seq):
        """
        One-hot encode the sequence.
        A: [1,0,0,0], C: [0,1,0,0], G: [0,0,1,0], T: [0,0,0,1], N: [0,0,0,0]
        """
        mapping = {
            'A': [1, 0, 0, 0],
            'C': [0, 1, 0, 0],
            'G': [0, 0, 1, 0],
            'T': [0, 0, 0, 1],
            'N': [0, 0, 0, 0],
            'a': [1, 0, 0, 0],
            'c': [0, 1, 0, 0],
            'g': [0, 0, 1, 0],
            't': [0, 0, 0, 1],
            'n': [0, 0, 0, 0]
        }
        
        # Pre-allocate numpy array for speed
        encoded = np.zeros((len(seq), 4), dtype=np.float32)
        
        for i, char in enumerate(seq):
            if char in mapping:
                encoded[i] = mapping[char]
        
        return encoded

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        gene_id, label = self.samples[idx]
        seq = self.gene_seqs[gene_id]
        
        # Ensure sequence length is 4500 (pad or crop if necessary, though data should be clean)
        if len(seq) > self.seq_len:
            start = (len(seq) - self.seq_len) // 2
            seq = seq[start:start+self.seq_len]
        elif len(seq) < self.seq_len:
            # Simple padding with Ns if too short (shouldn't happen based on user description)
            seq = seq + 'N' * (self.seq_len - len(seq))
            
        # One-hot encoding
        encoded_seq = self._one_hot_encode(seq)
        
        # Transpose to (4, 4500) for PyTorch Conv1d
        encoded_seq = encoded_seq.transpose(1, 0)
        
        return torch.from_numpy(encoded_seq), torch.tensor(label, dtype=torch.long)
