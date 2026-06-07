"""
Real-time Training Monitor - Shows Live Epochs
"""
import time
import subprocess
import os
from datetime import datetime

def monitor_training():
    """Continuously display training progress"""
    log_file = "logs/final_10_model_training.log"
    last_position = 0
    model_count = 0
    
    print("\n" + "="*90)
    print("           📊 LIVE 10-MODEL TRAINING MONITOR - EPOCHS TRACKER")
    print("="*90)
    print()
    
    while True:
        try:
            # Read log file
            if os.path.exists(log_file):
                with open(log_file, 'r') as f:
                    lines = f.readlines()
                
                # Extract current training info
                current_model = None
                current_epoch = None
                current_loss = None
                current_acc = None
                completed_models = []
                
                for line in lines:
                    # Track completed models
                    if " - Accuracy:" in line and "0." in line:
                        parts = line.split(" - Accuracy: ")
                        if len(parts) == 2:
                            model_name = parts[0].split("   ")[-1]
                            accuracy = parts[1].strip()
                            completed_models.append(f"{model_name}: {accuracy}")
                    
                    # Track current training
                    if "Epoch" in line and "/50" in line:
                        try:
                            # Extract model name and epoch info
                            if "Training " in line:
                                current_model = line.split("Training ")[-1].split("...")[0]
                            
                            # Parse epoch number
                            epoch_part = line.split("Epoch ")[-1]
                            epoch_nums = epoch_part.split("/50")[0]
                            current_epoch = epoch_nums
                            
                            # Parse loss and accuracy
                            if "Loss" in line:
                                loss_part = line.split("Loss ")[-1]
                                current_loss = loss_part.split(" Acc")[0]
                            
                            if "Acc" in line:
                                acc_part = line.split("Acc ")[-1]
                                current_acc = acc_part.strip()
                        except:
                            pass
                
                # Clear screen
                os.system('cls' if os.name == 'nt' else 'clear')
                
                print("\n" + "="*90)
                print(f"           📊 LIVE 10-MODEL TRAINING MONITOR")
                print(f"           Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
                print("="*90)
                
                # Show completed models
                print(f"\n✅ COMPLETED MODELS ({len(completed_models)}/10):")
                print("-" * 90)
                for model in completed_models:
                    print(f"   {model}")
                
                # Show current training
                print(f"\n🔄 CURRENTLY TRAINING:")
                print("-" * 90)
                if current_model and current_epoch:
                    total = 50
                    current = int(current_epoch)
                    progress = (current / total) * 100
                    bar_length = 50
                    filled = int(bar_length * current / total)
                    bar = "█" * filled + "░" * (bar_length - filled)
                    
                    print(f"\n   Model: {current_model}")
                    print(f"   Epoch: {current_epoch}/50")
                    print(f"   Progress: [{bar}] {progress:.1f}%")
                    if current_loss and current_acc:
                        print(f"   Loss: {current_loss} | Accuracy: {current_acc}")
                else:
                    print("   Loading training data...")
                
                # Show pending models
                pending = 10 - len(completed_models) - (1 if current_model else 0)
                print(f"\n⏳ PENDING MODELS ({pending}):")
                print("-" * 90)
                pending_models = [
                    "Transformer (Deep Learning)",
                    "GRU (Deep Learning)",
                    "CNN_LSTM (Deep Learning)",
                    "BiLSTM (Deep Learning)",
                    "Decision Tree (Classical ML)",
                    "KNN (Classical ML)",
                    "SVM (Classical ML)",
                    "Naive Bayes (Classical ML)"
                ]
                
                idx = 0
                for model in pending_models:
                    if idx < pending:
                        print(f"   ⏸️  {model}")
                        idx += 1
                
                print("\n" + "="*90)
                print(f"   Status: {len(completed_models)}/10 models completed")
                print(f"   Last Update: {datetime.now().strftime('%H:%M:%S')}")
                print("="*90 + "\n")
            
            # Check if results are ready
            if os.path.exists("results/model_comparison/FINAL_MODEL_RESULTS.csv"):
                print("\n✨ ✨ ✨ ALL MODELS COMPLETED! FINAL RESULTS READY! ✨ ✨ ✨\n")
                break
            
            time.sleep(3)
        
        except KeyboardInterrupt:
            print("\n\n[Monitoring stopped by user]\n")
            break
        except Exception as e:
            print(f"Error: {e}")
            time.sleep(5)

if __name__ == "__main__":
    monitor_training()
