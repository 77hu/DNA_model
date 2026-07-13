
import os
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from collections import Counter
import glob

# Style settings
plt.style.use('ggplot')
sns.set_palette("husl")

def load_genes(classes_dir, temp):
    """Load gene IDs for UP, DOWN, and NC for a given temperature."""
    data = {'UP': set(), 'DOWN': set(), 'NC': set()}
    
    # UP
    up_file = os.path.join(classes_dir, f'df_up_{temp}_genes.txt')
    if os.path.exists(up_file):
        with open(up_file, 'r') as f: data['UP'] = set(l.strip() for l in f if l.strip())
            
    # DOWN
    down_file = os.path.join(classes_dir, f'df_down_{temp}_genes.txt')
    if os.path.exists(down_file):
        with open(down_file, 'r') as f: data['DOWN'] = set(l.strip() for l in f if l.strip())
            
    # NC (Assume common?)
    nc_file = os.path.join(classes_dir, 'df_none_expressed_genes.txt')
    if os.path.exists(nc_file):
        with open(nc_file, 'r') as f: data['NC'] = set(l.strip() for l in f if l.strip())
            
    return data

def plot_class_distribution(all_data, temps):
    """Plot bar chart of class counts per temperature."""
    rows = []
    for t in temps:
        d = all_data[t]
        rows.append({'Temperature': t, 'Class': 'UP', 'Count': len(d['UP'])})
        rows.append({'Temperature': t, 'Class': 'DOWN', 'Count': len(d['DOWN'])})
        rows.append({'Temperature': t, 'Class': 'NC', 'Count': len(d['NC'])})
        
    df = pd.DataFrame(rows)
    
    plt.figure(figsize=(10, 6))
    sns.barplot(data=df, x='Temperature', y='Count', hue='Class')
    plt.title('Gene Class Distribution across Temperatures')
    plt.ylabel('Number of Genes')
    plt.tight_layout()
    plt.savefig('distribution_classes.png')
    print("Saved distribution_classes.png")

def analyze_sequences(fasta_path):
    """Analyze sequence lengths and GC content."""
    seq_lens = []
    gc_contents = []
    
    print(f"Reading FASTA: {fasta_path}...")
    with open(fasta_path, 'r') as f:
        seq = ""
        for line in f:
            line = line.strip()
            if line.startswith(">"):
                if seq:
                    seq_lens.append(len(seq))
                    gc = (seq.count('G') + seq.count('C') + seq.count('g') + seq.count('c')) / len(seq)
                    gc_contents.append(gc)
                seq = ""
            else:
                seq += line
        if seq:
            seq_lens.append(len(seq))
            gc = (seq.count('G') + seq.count('C') + seq.count('g') + seq.count('c')) / len(seq)
            gc_contents.append(gc)
            
    # Plot Length Dist
    plt.figure(figsize=(10, 5))
    sns.histplot(seq_lens, bins=30, kde=True)
    plt.title('Sequence Length Distribution')
    plt.xlabel('Length (bp)')
    plt.tight_layout()
    plt.savefig('distribution_length.png')
    print("Saved distribution_length.png")
    
    # Plot GC Content Dist
    plt.figure(figsize=(10, 5))
    sns.histplot(gc_contents, bins=30, kde=True, color='green')
    plt.title('GC Content Distribution')
    plt.xlabel('GC Content Ratio')
    plt.tight_layout()
    plt.savefig('distribution_gc.png')
    print("Saved distribution_gc.png")

def main():
    classes_dir = 'classes_data'
    temps = ['27', '30', '33', '36', '39']
    
    # 1. Class Distribution
    all_data = {t: load_genes(classes_dir, t) for t in temps}
    plot_class_distribution(all_data, temps)
    
    # 2. Sequence Analysis (if fasta exists)
    fasta_file = 'TAIR10_chr_all.fas_upstream_2000_ingene_500_downstream_2000.fas'
    if os.path.exists(fasta_file):
        analyze_sequences(fasta_file)
    else:
        print(f"Warning: {fasta_file} not found, skipping sequence analysis.")

if __name__ == "__main__":
    main()
