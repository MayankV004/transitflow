# =============================================================================
# MAIN RUNNER SCRIPT
# run_all.py
# Purpose: Execute all project phases in sequence.
#          Run this from the transport_ml_project/scripts directory.
#
# Usage:
#   cd "d:/Sem 6/Data Warehousing Data Mining/Project/transport_ml_project/scripts"
#   python run_all.py
#
# Or run individual phases:
#   python 01_load_and_profile.py
#   python 02_data_cleaning.py
#   etc.
# =============================================================================

import os
import subprocess
import time

print("╔═══════════════════════════════════════════════════════════╗")
print("║  PUBLIC TRANSPORT DELAY ANALYSIS — FULL PIPELINE        ║")
print("║  Data Warehousing & Data Mining Project                 ║")
print("╚═══════════════════════════════════════════════════════════╝\n")

# Make sure we are in the scripts directory
current_dir = os.path.basename(os.getcwd())
if current_dir != "scripts":
    if os.path.exists("scripts"):
        os.chdir("scripts")
        print("Switched working directory to 'scripts' folder.\n")
    else:
        print("ERROR: Please run this script from the 'transport_ml_project/scripts' directory.")
        exit(1)

scripts = [
    "01_load_and_profile.py",
    "02_data_cleaning.py",
    "03_transformation.py",
    "04_eda.py",
    "05_pca.py",
    "06_clustering.py",
    "07_classification.py",
    "08_lstm.py",
    "09_propagation.py",
    "10_reporting.py"
]

total_start_time = time.time()

for script in scripts:
    print(f"\n>>>>> EXECUTING: {script} <<<<<")
    if not os.path.exists(script):
        print(f"ERROR: {script} not found! Stopping execution.")
        exit(1)
        
    start_time = time.time()
    
    # Run the script and stream output
    result = subprocess.run(["python", script], text=True)
    
    end_time = time.time()
    elapsed = end_time - start_time
    
    if result.returncode != 0:
        print(f"ERROR: {script} failed with exit code {result.returncode}")
        exit(1)
    
    print(f"\n>>>>> COMPLETED: {script} (Time: {elapsed:.1f} seconds) <<<<<\n")
    print("-" * 80)

total_time = (time.time() - total_start_time) / 60.0

print("\n╔══════════════════════════════════════════════════════════════════════════════╗")
print("║  PIPELINE EXECUTION COMPLETE                                               ║")
print(f"║  Total time: {total_time:.1f} minutes                                              ║")
print("╚══════════════════════════════════════════════════════════════════════════════╝")
