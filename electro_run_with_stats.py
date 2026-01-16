# run_analysis.py
"""
Simple script to run electrophysiology analysis and comparisons.
"""

from electrofunction import process_neuro_data
from electro_stats import run_full_statistical_comparison
import numpy as np

# ========== USER INPUTS ==========
INPUT_FILE_C9 = r'D:\Segni files\SCO N6C9 D120\N6C9 - Bros - D120- TTX__00.brw'
INPUT_FILE_ISO = r'D:\Segni files\SCO N6ISO D120\N6ISO - Bros - D120- TTX__00.brw'  # Example
TEMP_FOLDER = r'D:\temp_brw'
RESULTS_FOLDER_C9 = r'D:\Segni files\figures and results\c9'
RESULTS_FOLDER_ISO = r'D:\Segni files\figures and results\iso'
COMPARISON_FOLDER = r'D:\Segni files\figures and results\comparison'
# =================================

print("="*60)
print("ANALYSIS PIPELINE: C9 vs ISOGENIC COMPARISON")
print("="*60)

# Step 1: Analyze C9 data
print("\n1. Analyzing C9 data...")
results_c9 = process_neuro_data(
    file_name_psd=INPUT_FILE_C9,
    output_dir=TEMP_FOLDER,
    save_folder=RESULTS_FOLDER_C9,
    output_name='C9'
)

# Step 2: Analyze Isogenic data
print("\n2. Analyzing Isogenic data...")
results_iso = process_neuro_data(
    file_name_psd=INPUT_FILE_ISO,
    output_dir=TEMP_FOLDER,
    save_folder=RESULTS_FOLDER_ISO,
    output_name='Isogenic'
)

# Step 3: Run statistical comparison
print("\n3. Running statistical comparisons...")
comparison_results = run_full_statistical_comparison(
    file_c9=f"{TEMP_FOLDER}/trace_uV_cleaned_c9.h5",
    file_isogenic=f"{TEMP_FOLDER}/trace_uV_cleaned_iso.h5",
    results_folder=COMPARISON_FOLDER,
    ch_list=list(range(200)),  # Compare first 200 channels
    fs=20000,
    window_ms=3
)

print("\n" + "="*60)
print("PIPELINE COMPLETE!")
print("="*60)
print(f"Individual results saved to: {RESULTS_FOLDER_C9} and {RESULTS_FOLDER_ISO}")
print(f"Comparison results saved to: {COMPARISON_FOLDER}")