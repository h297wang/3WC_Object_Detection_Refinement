#!/usr/bin/env python3
"""
Detection Merger (Legacy)
========================

This module provides basic detection merging capabilities.
It has been superseded by enhanced_detection_merger.py which provides
more advanced features including TP-priority logic and spatial FP filtering.

This file is kept for backward compatibility.
"""

import os
import sys
import pandas as pd
import numpy as np
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).parent))


class DetectionMerger:
    """
    Basic detection merger for combining original and cropped detection results.
    """
    
    def __init__(self, model_path):
        """
        Initialize the detection merger.
        
        Args:
            model_path (str): Path to YOLO model
        """
        self.model_path = model_path
    
    def merge_detections(self, original_df, cropped_df):
        """
        Merge original and cropped detection dataframes.
        
        Args:
            original_df (pd.DataFrame): Original detection dataframe
            cropped_df (pd.DataFrame): Cropped detection dataframe
            
        Returns:
            pd.DataFrame: Merged dataframe
        """
        print("Warning: Using legacy DetectionMerger. Consider using EnhancedDetectionMerger instead.")
        
        # Simple merging logic - use cropped if original is missing
        merged_df = original_df.copy()
        
        for idx in merged_df.index:
            if merged_df.loc[idx, 'missing'] == 1 and idx < len(cropped_df):
                if cropped_df.loc[idx, 'missing'] == 0:
                    merged_df.loc[idx] = cropped_df.loc[idx]
        
        return merged_df


def main():
    """Main function - redirects to enhanced merger."""
    print("="*80)
    print("DETECTION MERGER (LEGACY)")
    print("="*80)
    print()
    print("This is a legacy detection merger.")
    print("Please use enhanced_detection_merger.py instead for:")
    print("  - TP-priority merging logic")
    print("  - Spatial FP filtering")
    print("  - Improved speed calculation")
    print("  - Better quality metrics")
    print()
    print("To use the enhanced merger:")
    print("  from enhanced_detection_merger import EnhancedDetectionMerger")
    print("="*80)


if __name__ == "__main__":
    main()


