import os
import subprocess
import time

temperatures = ['27', '30', '33', '36', '39']
output_dir = 'final_results'

if not os.path.exists(output_dir):
    os.makedirs(output_dir)

start_time = time.time()

for temp in temperatures:
    print(f"\n{'='*50}")
    print(f"Starting training for temperature {temp}°C")
    print(f"{'='*50}\n")
    
    cmd = [
        "python", "train.py",
        "--temperature", temp,
        "--output_dir", output_dir,
        "--epochs", "50", 
        "--batch_size", "16",
        "--patience", "10",
        "--lr", "1e-4",
        "--weight_decay", "1e-3" 
    ]
    
    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        print(f"Error training for temperature {temp}: {e}")
        # Continue to next temperature even if one fails
        continue

end_time = time.time()
print(f"\nAll training completed in {(end_time - start_time)/60:.2f} minutes.")
