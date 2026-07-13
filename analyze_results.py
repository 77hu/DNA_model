import os
import json
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import glob

def plot_history(history_file, output_path):
    with open(history_file, 'r') as f:
        history = json.load(f)
        
    epochs = range(1, len(history['train_loss']) + 1)
    
    plt.figure(figsize=(12, 5))
    
    # Loss
    plt.subplot(1, 2, 1)
    plt.plot(epochs, history['train_loss'], 'b-', label='Train Loss')
    plt.plot(epochs, history['val_loss'], 'r-', label='Val Loss')
    plt.title('Loss Curve')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    
    # Accuracy
    plt.subplot(1, 2, 2)
    plt.plot(epochs, history['train_acc'], 'b-', label='Train Acc')
    plt.plot(epochs, history['val_acc'], 'r-', label='Val Acc')
    plt.title('Accuracy Curve')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()

def analyze(results_dir):
    print(f"Analyzing results in {results_dir}...")
    
    # Find all history files
    history_files = glob.glob(os.path.join(results_dir, 'history_*.json'))
    
    if not history_files:
        print("No history files found!")
        return

    # Plot for each temperature
    for hf in history_files:
        temp = hf.split('_')[-1].split('.')[0]
        output_plot = os.path.join(results_dir, f'plot_{temp}.png')
        print(f"Generating plot for {temp}°C -> {output_plot}")
        plot_history(hf, output_plot)
        
    print("Analysis complete.")

if __name__ == "__main__":
    analyze('final_results')
