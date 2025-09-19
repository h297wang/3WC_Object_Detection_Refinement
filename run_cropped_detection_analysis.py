#!/usr/bin/env python3
"""
Cropped Detection Analysis
=========================

This script analyzes cropped video detection results and compares them
with original detection results to evaluate the effectiveness of the
cropping approach.

Workflow:
1. Load cropped detection results
2. Load original detection results
3. Compare detection quality metrics
4. Generate analysis visualizations
5. Save comparison results

INPUTS:
- Cropped detection CSV files
- Original detection CSV files
- Model paths

OUTPUTS:
- Comparison analysis results
- Quality metrics comparison
- Visualization plots
"""

import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from datetime import datetime

# Add project root to path
sys.path.append(str(Path(__file__).parent))

from metrics.metrics import compute_metrics


def load_cropped_detection_data(cropped_csv_path):
    """
    Load cropped detection data.
    
    Args:
        cropped_csv_path (str): Path to cropped detection CSV
    
    Returns:
        pd.DataFrame: Cropped detection data
    """
    if not os.path.exists(cropped_csv_path):
        print(f"Warning: Cropped detection file not found: {cropped_csv_path}")
        return None
    
    try:
        df = pd.read_csv(cropped_csv_path)
        print(f"Loaded cropped detection data: {len(df)} frames")
        return df
    except Exception as e:
        print(f"Error loading cropped detection data: {e}")
        return None


def load_original_detection_data(original_csv_path):
    """
    Load original detection data.
    
    Args:
        original_csv_path (str): Path to original detection CSV
    
    Returns:
        pd.DataFrame: Original detection data
    """
    if not os.path.exists(original_csv_path):
        print(f"Warning: Original detection file not found: {original_csv_path}")
        return None
    
    try:
        df = pd.read_csv(original_csv_path)
        print(f"Loaded original detection data: {len(df)} frames")
        return df
    except Exception as e:
        print(f"Error loading original detection data: {e}")
        return None


def compare_detection_quality(cropped_df, original_df, model_name):
    """
    Compare detection quality between cropped and original results.
    
    Args:
        cropped_df (pd.DataFrame): Cropped detection data
        original_df (pd.DataFrame): Original detection data
        model_name (str): Name of the model
    
    Returns:
        dict: Comparison results
    """
    if cropped_df is None or original_df is None:
        return None
    
    print(f"\nComparing detection quality for {model_name}...")
    
    # Basic statistics
    cropped_detections = len(cropped_df[cropped_df['missing'] == 0])
    original_detections = len(original_df[original_df['missing'] == 0])
    
    cropped_total = len(cropped_df)
    original_total = len(original_df)
    
    # Detection rates
    cropped_detection_rate = cropped_detections / cropped_total if cropped_total > 0 else 0
    original_detection_rate = original_detections / original_total if original_total > 0 else 0
    
    # Confidence statistics
    cropped_conf_mean = cropped_df['conf'].mean() if 'conf' in cropped_df.columns else 0
    original_conf_mean = original_df['conf'].mean() if 'conf' in original_df.columns else 0
    
    cropped_conf_std = cropped_df['conf'].std() if 'conf' in cropped_df.columns else 0
    original_conf_std = original_df['conf'].std() if 'conf' in original_df.columns else 0
    
    comparison_results = {
        'model_name': model_name,
        'cropped': {
            'total_frames': cropped_total,
            'detections': cropped_detections,
            'detection_rate': cropped_detection_rate,
            'conf_mean': cropped_conf_mean,
            'conf_std': cropped_conf_std
        },
        'original': {
            'total_frames': original_total,
            'detections': original_detections,
            'detection_rate': original_detection_rate,
            'conf_mean': original_conf_mean,
            'conf_std': original_conf_std
        }
    }
    
    # Calculate improvements
    detection_rate_improvement = cropped_detection_rate - original_detection_rate
    conf_improvement = cropped_conf_mean - original_conf_mean
    
    comparison_results['improvements'] = {
        'detection_rate_diff': detection_rate_improvement,
        'confidence_diff': conf_improvement
    }
    
    print(f"  Cropped detection rate: {cropped_detection_rate:.3f}")
    print(f"  Original detection rate: {original_detection_rate:.3f}")
    print(f"  Detection rate improvement: {detection_rate_improvement:+.3f}")
    print(f"  Confidence improvement: {conf_improvement:+.3f}")
    
    return comparison_results


def create_comparison_visualizations(comparison_results, output_dir):
    """
    Create visualizations for detection quality comparison.
    
    Args:
        comparison_results (list): List of comparison results
        output_dir (str): Output directory for plots
    """
    if not comparison_results:
        print("No comparison results to visualize")
        return
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Extract data for plotting
    models = [result['model_name'] for result in comparison_results]
    cropped_rates = [result['cropped']['detection_rate'] for result in comparison_results]
    original_rates = [result['original']['detection_rate'] for result in comparison_results]
    cropped_conf = [result['cropped']['conf_mean'] for result in comparison_results]
    original_conf = [result['original']['conf_mean'] for result in comparison_results]
    
    # Create comparison plots
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Detection rate comparison
    x = np.arange(len(models))
    width = 0.35
    
    axes[0, 0].bar(x - width/2, original_rates, width, label='Original', alpha=0.8)
    axes[0, 0].bar(x + width/2, cropped_rates, width, label='Cropped', alpha=0.8)
    axes[0, 0].set_xlabel('Models')
    axes[0, 0].set_ylabel('Detection Rate')
    axes[0, 0].set_title('Detection Rate Comparison')
    axes[0, 0].set_xticks(x)
    axes[0, 0].set_xticklabels(models, rotation=45)
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Confidence comparison
    axes[0, 1].bar(x - width/2, original_conf, width, label='Original', alpha=0.8)
    axes[0, 1].bar(x + width/2, cropped_conf, width, label='Cropped', alpha=0.8)
    axes[0, 1].set_xlabel('Models')
    axes[0, 1].set_ylabel('Mean Confidence')
    axes[0, 1].set_title('Confidence Comparison')
    axes[0, 1].set_xticks(x)
    axes[0, 1].set_xticklabels(models, rotation=45)
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Detection rate improvement
    improvements = [result['improvements']['detection_rate_diff'] for result in comparison_results]
    colors = ['green' if imp > 0 else 'red' for imp in improvements]
    axes[1, 0].bar(x, improvements, color=colors, alpha=0.8)
    axes[1, 0].set_xlabel('Models')
    axes[1, 0].set_ylabel('Detection Rate Improvement')
    axes[1, 0].set_title('Detection Rate Improvement (Cropped - Original)')
    axes[1, 0].set_xticks(x)
    axes[1, 0].set_xticklabels(models, rotation=45)
    axes[1, 0].axhline(y=0, color='black', linestyle='-', alpha=0.3)
    axes[1, 0].grid(True, alpha=0.3)
    
    # Confidence improvement
    conf_improvements = [result['improvements']['confidence_diff'] for result in comparison_results]
    colors = ['green' if imp > 0 else 'red' for imp in conf_improvements]
    axes[1, 1].bar(x, conf_improvements, color=colors, alpha=0.8)
    axes[1, 1].set_xlabel('Models')
    axes[1, 1].set_ylabel('Confidence Improvement')
    axes[1, 1].set_title('Confidence Improvement (Cropped - Original)')
    axes[1, 1].set_xticks(x)
    axes[1, 1].set_xticklabels(models, rotation=45)
    axes[1, 1].axhline(y=0, color='black', linestyle='-', alpha=0.3)
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f"{output_dir}/cropped_vs_original_comparison.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Comparison visualizations saved to: {output_dir}")


def run_cropped_detection_analysis(output_base_dir="./output"):
    """
    Run cropped detection analysis for all models.
    
    Args:
        output_base_dir (str): Base directory for outputs
    """
    print("="*80)
    print("CROPPED DETECTION ANALYSIS")
    print("="*80)
    
    # Configuration
    models = ['yolov5_50', 'yolov5_100', 'yolov8_50', 'yolov8_100', 'yolov10_50', 'yolov10_100']
    
    # Create output directory
    output_dir = Path(output_base_dir)
    analysis_dir = output_dir / "cropped_analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    
    comparison_results = []
    
    for model in models:
        print(f"\nProcessing {model}...")
        
        # File paths
        cropped_csv_path = f"./output/data/cropped_dfs/step1_to_cropped_{model}_*_cropped_speed_score.csv"
        original_csv_path = f"./output/data/phase1_step1_analysis_{model}_merged.csv"
        
        # Find the most recent cropped file
        import glob
        cropped_files = glob.glob(cropped_csv_path)
        if not cropped_files:
            print(f"  No cropped detection files found for {model}")
            continue
        
        cropped_csv_path = max(cropped_files, key=os.path.getctime)
        
        # Load data
        cropped_df = load_cropped_detection_data(cropped_csv_path)
        original_df = load_original_detection_data(original_csv_path)
        
        # Compare quality
        comparison_result = compare_detection_quality(cropped_df, original_df, model)
        if comparison_result:
            comparison_results.append(comparison_result)
    
    if not comparison_results:
        print("\nNo comparison results generated. Check file paths and data availability.")
        return
    
    # Create visualizations
    print(f"\nCreating comparison visualizations...")
    create_comparison_visualizations(comparison_results, str(analysis_dir))
    
    # Save comparison results
    comparison_df = pd.DataFrame([
        {
            'Model': result['model_name'],
            'Original_Detection_Rate': result['original']['detection_rate'],
            'Cropped_Detection_Rate': result['cropped']['detection_rate'],
            'Detection_Rate_Improvement': result['improvements']['detection_rate_diff'],
            'Original_Confidence': result['original']['conf_mean'],
            'Cropped_Confidence': result['cropped']['conf_mean'],
            'Confidence_Improvement': result['improvements']['confidence_diff']
        }
        for result in comparison_results
    ])
    
    comparison_csv_path = analysis_dir / "cropped_vs_original_comparison.csv"
    comparison_df.to_csv(comparison_csv_path, index=False)
    print(f"Comparison results saved to: {comparison_csv_path}")
    
    # Print summary
    print("\n" + "="*80)
    print("CROPPED DETECTION ANALYSIS SUMMARY")
    print("="*80)
    
    print("\nDETECTION RATE IMPROVEMENTS:")
    for result in comparison_results:
        model = result['model_name']
        improvement = result['improvements']['detection_rate_diff']
        print(f"  {model}: {improvement:+.3f}")
    
    print("\nCONFIDENCE IMPROVEMENTS:")
    for result in comparison_results:
        model = result['model_name']
        improvement = result['improvements']['confidence_diff']
        print(f"  {model}: {improvement:+.3f}")
    
    print(f"\nResults saved to: {analysis_dir}")
    print("="*80)


def main():
    """Main function."""
    print("Football Video Analysis - Cropped Detection Analysis")
    print("="*80)
    
    try:
        run_cropped_detection_analysis()
        print("\nCropped detection analysis completed successfully!")
    except Exception as e:
        print(f"\nError during analysis: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()


