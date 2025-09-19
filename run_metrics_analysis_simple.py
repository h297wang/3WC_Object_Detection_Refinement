#!/usr/bin/env python3
"""
Comprehensive Metrics Analysis for Football Video Detection
==========================================================

This script performs comprehensive metrics analysis across different models and iterations:
- Original Detection (phase1 results)
- Cropped Video Detection (step1_to_cropped results)  
- Enhanced Merging Detection (iter1 enhanced merging results)

The analysis includes:
1. Basic detection metrics (Precision, Recall, F1, MOTA, MOTP)
2. Confidence analysis (calibration, optimal thresholds)
3. Model comparison visualizations
4. Detailed analysis plots
"""

import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import glob
from datetime import datetime

# Add project root to path
sys.path.append(str(Path(__file__).parent))

from metrics.metrics import compute_metrics, confidence_analysis


def load_ground_truth(gt_path="./df_records/GT_bbox_final.csv"):
    """Load ground truth data."""
    print(f"Loading ground truth from: {gt_path}")
    gt_df = pd.read_csv(gt_path)
    print(f"Loaded {len(gt_df)} ground truth frames")
    return gt_df


def find_data_files():
    """Find all available data files for analysis."""
    models = ['yolov5_50', 'yolov5_100', 'yolov8_50', 'yolov8_100', 'yolov10_50', 'yolov10_100']
    data_files = {}
    
    for model in models:
        data_files[model] = {}
        
        # 1. Original Detection (phase1 results)
        original_pattern = f"output/data/phase1_step1_analysis_{model}_merged.csv"
        if os.path.exists(original_pattern):
            data_files[model]['original'] = original_pattern
            print(f"Found original data for {model}")
        else:
            print(f"Original data not found for {model}")
        
        # 2. Cropped Detection (step1_to_cropped results)
        cropped_pattern = f"output/data/cropped_dfs/step1_to_cropped_{model}_*_cropped_speed_score.csv"
        cropped_files = glob.glob(cropped_pattern)
        if cropped_files:
            # Use the most recent cropped file
            data_files[model]['cropped'] = max(cropped_files, key=os.path.getctime)
            print(f"Found cropped data for {model}: {os.path.basename(data_files[model]['cropped'])}")
        else:
            print(f"Cropped data not found for {model}")
        
        # 3. Enhanced Detection (iter1 enhanced merging results)
        enhanced_path = f"output/enhanced/{model}/{model}_iter1_merged_result_df.csv"
        if os.path.exists(enhanced_path):
            data_files[model]['enhanced'] = enhanced_path
            print(f"Found enhanced data for {model}")
        else:
            print(f"Enhanced data not found for {model}")
    
    return data_files


def load_detection_data(file_path, data_type="unknown"):
    """Load and prepare detection data."""
    print(f"Loading {data_type} data from: {file_path}")
    
    try:
        df = pd.read_csv(file_path)
        print(f"Loaded {len(df)} frames")
        print(f"Columns: {list(df.columns)}")
        
        # Check required columns and handle different naming conventions
        required_columns = ['frame', 'x1', 'y1', 'x2', 'y2', 'conf']
        missing_columns = [col for col in required_columns if col not in df.columns]
        
        # Handle original data with suffixed columns
        if missing_columns and 'x1_speed_score' in df.columns:
            print(f"Detected original data format with suffixed columns")
            # Use speed_score columns for original data
            df = df.rename(columns={
                'x1_speed_score': 'x1',
                'y1_speed_score': 'y1', 
                'x2_speed_score': 'x2',
                'y2_speed_score': 'y2',
                'conf_speed_score': 'conf',
                'cx_speed_score': 'cx',
                'cy_speed_score': 'cy',
                'missing_speed_score': 'missing'
            })
            print(f"Renamed columns for compatibility")
        
        # Re-check required columns
        missing_columns = [col for col in required_columns if col not in df.columns]
        if missing_columns:
            print(f"Missing required columns: {missing_columns}")
            return None
        
        # Handle cropped data coordinate offset
        if 'cropped' in data_type:
            print(f"Detected cropped data - applying coordinate offset")
            df = apply_cropped_window_offset(df, data_type)
        
        # Add center coordinates if not present
        if 'cx' not in df.columns:
            df['cx'] = (df['x1'] + df['x2']) / 2
        if 'cy' not in df.columns:
            df['cy'] = (df['y1'] + df['y2']) / 2
        
        # Add missing flag if not present
        if 'missing' not in df.columns:
            df['missing'] = df[['x1', 'y1', 'x2', 'y2']].isnull().any(axis=1).astype(int)
        
        # Ensure confidence is numeric
        df['conf'] = pd.to_numeric(df['conf'], errors='coerce')
        # Remove rows with invalid confidence values
        df = df.dropna(subset=['conf'])
        
        return df
        
    except Exception as e:
        print(f"Error loading {data_type} data: {e}")
        return None


def apply_cropped_window_offset(df, data_type):
    """Apply cropped window offset to convert coordinates back to full video space."""
    # Extract model name from data_type (e.g., "yolov5_50_cropped" -> "yolov5_50")
    model_name = data_type.replace('_cropped', '')
    
    # Load cropped window coordinates
    window_file = f"output/cropped/phase1_step1_analysis_{model_name}_cropped_window_xy.csv"
    
    if not os.path.exists(window_file):
        print(f"Warning: Cropped window file not found: {window_file}")
        return df
    
    try:
        window_df = pd.read_csv(window_file)
        print(f"Loaded cropped window data: {len(window_df)} frames")
        
        # Add frame column to window_df if it doesn't exist
        if 'frame' not in window_df.columns:
            window_df['frame'] = range(len(window_df))
        
        # Merge with detection data to get window offsets
        df_merged = df.merge(window_df, on='frame', how='left', suffixes=('', '_window'))
        
        # Apply offset to coordinates (only for non-missing detections)
        mask = df_merged['missing'] == 0
        
        # Add window offset (x1, y1) to detection coordinates
        df_merged.loc[mask, 'x1'] = df_merged.loc[mask, 'x1'] + df_merged.loc[mask, 'x1_window']
        df_merged.loc[mask, 'y1'] = df_merged.loc[mask, 'y1'] + df_merged.loc[mask, 'y1_window']
        df_merged.loc[mask, 'x2'] = df_merged.loc[mask, 'x2'] + df_merged.loc[mask, 'x1_window']  # Same x1 offset
        df_merged.loc[mask, 'y2'] = df_merged.loc[mask, 'y2'] + df_merged.loc[mask, 'y1_window']  # Same y1 offset
        
        # Remove window columns
        df_merged = df_merged.drop(columns=['x1_window', 'y1_window', 'x2_window', 'y2_window'])
        
        print(f"Applied coordinate offset to {mask.sum()} detections")
        return df_merged
        
    except Exception as e:
        print(f"Error applying cropped window offset: {e}")
        return df


def calculate_all_metrics(gt_df, data_files):
    """Calculate metrics for all model/iteration combinations."""
    print("\n" + "="*80)
    print("CALCULATING COMPREHENSIVE METRICS")
    print("="*80)
    
    results = {}
    models = list(data_files.keys())
    
    for model in models:
        print(f"\nProcessing {model}...")
        results[model] = {}
        
        for iteration, file_path in data_files[model].items():
            if file_path is None:
                print(f"Skipping {iteration} - no data file")
                continue
                
            print(f"Calculating metrics for {iteration}...")
            
            # Load detection data
            det_df = load_detection_data(file_path, f"{model}_{iteration}")
            if det_df is None:
                continue
            
            # Calculate basic metrics
            basic_metrics = compute_metrics(gt_df, det_df)
            
            # Calculate confidence analysis
            confidence_metrics = confidence_analysis(gt_df, det_df)
            
            results[model][iteration] = {
                'basic': basic_metrics,
                'confidence': confidence_metrics,
                'data_info': {
                    'num_frames': len(det_df),
                    'mean_confidence': det_df['conf'].mean(),
                    'std_confidence': det_df['conf'].std()
                }
            }
            
            print(f"  {iteration}: Precision={basic_metrics['Precision']:.3f}, "
                  f"Recall={basic_metrics['Recall']:.3f}, F1={basic_metrics['F1']:.3f}")
    
    return results


def create_metrics_summary_table(results):
    """Create a comprehensive metrics summary table."""
    print("\n" + "="*80)
    print("CREATING METRICS SUMMARY TABLE")
    print("="*80)
    
    summary_data = []
    for model in results:
        for iteration in results[model]:
            basic = results[model][iteration]['basic']
            data_info = results[model][iteration]['data_info']
            
            summary_data.append({
                'Model': model,
                'Iteration': iteration,
                'Frames': data_info['num_frames'],
                'Precision': basic['Precision'],
                'Recall': basic['Recall'],
                'F1': basic['F1'],
                'MOTA': basic['MOTA'],
                'MOTP': basic['MOTP'],
                'ID_Switches': basic['ID_Switches'],
                'Avg_Gap_Length': basic['Avg_Gap_Length'],
                'Mean_Confidence': data_info['mean_confidence'],
                'Std_Confidence': data_info['std_confidence']
            })
    
    summary_df = pd.DataFrame(summary_data)
    
    # Save summary table with timestamp to avoid permission issues
    from datetime import datetime
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = f"output/metrics_comprehensive_summary_{timestamp}.csv"
    summary_df.to_csv(output_path, index=False)
    print(f"Metrics summary saved to: {output_path}")
    
    # Display summary
    print("\nCOMPREHENSIVE METRICS SUMMARY:")
    print(summary_df.to_string(index=False, float_format='%.3f'))
    
    return summary_df


def create_simple_visualizations(results, output_dir="output/metrics_analysis"):
    """Create simple visualizations."""
    print("\n" + "="*80)
    print("CREATING VISUALIZATIONS")
    print("="*80)
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Set up plotting style
    plt.style.use('default')
    
    # 1. Simple bar chart comparison
    create_bar_chart_comparison(results, output_dir)
    
    # 2. Confidence analysis
    create_confidence_plots(results, output_dir)
    
    print(f"Visualizations saved to: {output_dir}")


def create_bar_chart_comparison(results, output_dir):
    """Create simple bar chart comparison."""
    print(f"Creating bar chart comparison...")
    
    metrics = ['Precision', 'Recall', 'F1', 'MOTA']
    iterations = ['original', 'cropped', 'enhanced']
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    axes = axes.flatten()
    
    for i, metric in enumerate(metrics):
        ax = axes[i]
        
        # Prepare data
        x = np.arange(len(results.keys()))
        width = 0.25
        
        for j, iteration in enumerate(iterations):
            values = []
            for model in results.keys():
                if iteration in results[model]:
                    values.append(results[model][iteration]['basic'][metric])
                else:
                    values.append(0)
            
            ax.bar(x + j * width, values, width, label=iteration, alpha=0.8)
        
        ax.set_xlabel('Models')
        ax.set_ylabel(metric)
        ax.set_title(f'{metric} Comparison Across Iterations')
        ax.set_xticks(x + width)
        ax.set_xticklabels(results.keys(), rotation=45)
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f"{output_dir}/metrics_comparison_bars.png", dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Bar chart comparison saved")


def create_confidence_plots(results, output_dir):
    """Create confidence analysis plots."""
    print(f"Creating confidence analysis plots...")
    
    # 1. Confidence vs Accuracy Scatter Plots
    create_confidence_scatter_plots(results, output_dir)
    
    # 2. Confidence Distribution Plots
    create_confidence_distribution_plots(results, output_dir)
    
    # 3. Precision-Recall Curves
    create_precision_recall_curves(results, output_dir)
    
    print(f"Confidence analysis plots saved")


def create_confidence_scatter_plots(results, output_dir):
    """Create improved confidence vs accuracy scatter plots."""
    print(f"Creating confidence vs accuracy scatter plots...")
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()
    
    for i, model in enumerate(results.keys()):
        if i >= len(axes):
            break
        ax = axes[i]
        
        for iteration in results[model]:
            confidence_data = results[model][iteration]['confidence']['calibration_data']
            if not confidence_data:
                continue
                
            conf_df = pd.DataFrame(confidence_data)
            # Filter out invalid data
            conf_df = conf_df.dropna()
            if len(conf_df) == 0:
                continue
            
            # Create scatter plot with jitter for better visualization
            y_jitter = np.random.normal(0, 0.02, len(conf_df))
            y_pos = conf_df['is_correct'].astype(int) + y_jitter
            colors = ['red' if not correct else 'green' for correct in conf_df['is_correct']]
            
            ax.scatter(conf_df['confidence'], y_pos, c=colors, alpha=0.6, s=20, label=iteration)
        
        ax.set_xlabel('Confidence Score')
        ax.set_ylabel('Detection Correctness')
        ax.set_title(f'{model} - Confidence vs Accuracy')
        ax.set_ylim(-0.2, 1.2)
        ax.set_yticks([0, 1])
        ax.set_yticklabels(['Incorrect', 'Correct'])
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    # Hide unused subplots
    for i in range(len(results.keys()), len(axes)):
        axes[i].set_visible(False)
    
    plt.tight_layout()
    plt.savefig(f"{output_dir}/confidence_vs_accuracy.png", dpi=300, bbox_inches='tight')
    plt.close()


def create_confidence_distribution_plots(results, output_dir):
    """Create confidence distribution plots."""
    print(f"Creating confidence distribution plots...")
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()
    
    for i, model in enumerate(results.keys()):
        if i >= len(axes):
            break
        ax = axes[i]
        
        for iteration in results[model]:
            confidence_data = results[model][iteration]['confidence']['calibration_data']
            if not confidence_data:
                continue
                
            conf_df = pd.DataFrame(confidence_data)
            conf_df = conf_df.dropna()
            if len(conf_df) == 0:
                continue
            
            # Create histogram
            ax.hist(conf_df['confidence'], bins=20, alpha=0.6, label=iteration, density=True)
        
        ax.set_xlabel('Confidence Score')
        ax.set_ylabel('Density')
        ax.set_title(f'{model} - Confidence Distribution')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    # Hide unused subplots
    for i in range(len(results.keys()), len(axes)):
        axes[i].set_visible(False)
    
    plt.tight_layout()
    plt.savefig(f"{output_dir}/confidence_distribution.png", dpi=300, bbox_inches='tight')
    plt.close()


def create_precision_recall_curves(results, output_dir):
    """Create Precision-Recall curves for each model."""
    print(f"Creating Precision-Recall curves...")
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()
    
    for i, model in enumerate(results.keys()):
        if i >= len(axes):
            break
        ax = axes[i]
        
        for iteration in results[model]:
            threshold_data = results[model][iteration]['confidence']['threshold_analysis']
            if not threshold_data:
                continue
                
            pr_df = pd.DataFrame(threshold_data)
            pr_df = pr_df.dropna()
            if len(pr_df) == 0:
                continue
            
            ax.plot(pr_df['recall'], pr_df['precision'], 'o-', linewidth=2, markersize=4, label=iteration)
        
        ax.set_xlabel('Recall')
        ax.set_ylabel('Precision')
        ax.set_title(f'{model} - Precision-Recall Curves')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
    
    # Hide unused subplots
    for i in range(len(results.keys()), len(axes)):
        axes[i].set_visible(False)
    
    plt.tight_layout()
    plt.savefig(f"{output_dir}/precision_recall_curves.png", dpi=300, bbox_inches='tight')
    plt.close()


def main():
    """Main function to run comprehensive metrics analysis."""
    print("COMPREHENSIVE METRICS ANALYSIS")
    print("="*80)
    
    try:
        # Step 1: Load ground truth
        gt_df = load_ground_truth()
        
        # Step 2: Find all data files
        data_files = find_data_files()
        
        # Step 3: Calculate all metrics
        results = calculate_all_metrics(gt_df, data_files)
        
        # Step 4: Create summary table
        summary_df = create_metrics_summary_table(results)
        
        # Step 5: Create visualizations
        create_simple_visualizations(results)
        
        print("\n" + "="*80)
        print("COMPREHENSIVE METRICS ANALYSIS COMPLETE!")
        print("="*80)
        print(f"Analyzed {len(results)} models across 3 iterations")
        print(f"Results saved to: output/metrics_analysis/")
        
    except Exception as e:
        print(f"\nError during analysis: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()