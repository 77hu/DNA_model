
import subprocess
import time
import sys
import os

def run_command(cmd):
    print(f"Running: {cmd}")
    # Run synchronously
    result = subprocess.run(cmd, shell=True)
    if result.returncode != 0:
        print(f"Error running command: {cmd}")
        return False
    return True

def main():
    temperatures = ['27', '30', '33', '36', '39']
    tasks = ['UP', 'DOWN']
    
    python_exe = sys.executable
    script_path = "train_binary.py"
    
    if not os.path.exists(script_path):
        print(f"Script {script_path} not found!")
        return

    print("Starting batch training for Binary Classification Models...")
    print("Strategy: Sequentially run UP then DOWN for each temperature.")
    
    for temp in temperatures:
        print(f"\n{'='*40}")
        print(f"Processing Temperature: {temp}°C")
        print(f"{'='*40}")
        
        for task in tasks:
            print(f"\n--- Task: {task} vs NC ---")
            
            # Construct command
            # Using same settings: freeze_backbone, 100 epochs, patience 15
            cmd = f'"{python_exe}" {script_path} --temperature {temp} --task {task} --freeze_backbone --epochs 100 --patience 15 --lr 5e-5'
            
            success = run_command(cmd)
            
            if not success:
                print(f"Failed to train {temp}°C {task}. Stopping batch.")
                # Decision: Continue to next or stop? Let's continue.
                # return 
            
            print(f"Finished {temp}°C {task}.")
            
    print("\nBatch training complete!")

if __name__ == "__main__":
    main()
