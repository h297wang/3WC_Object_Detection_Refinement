#!/usr/bin/env python3
"""
Comprehensive Metrics Analysis (Legacy)
======================================

This script was replaced by run_metrics_analysis_simple.py due to Unicode encoding issues.
Please use run_metrics_analysis_simple.py instead.

The comprehensive metrics analysis includes:
1. Basic detection metrics (Precision, Recall, F1, MOTA, MOTP)
2. Confidence analysis (calibration, optimal thresholds)
3. Model comparison visualizations
4. Detailed analysis plots
"""

import os
import sys
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).parent))

def main():
    """Main function - redirects to simple metrics analysis."""
    print("="*80)
    print("COMPREHENSIVE METRICS ANALYSIS (LEGACY)")
    print("="*80)
    print()
    print("This script has been replaced by run_metrics_analysis_simple.py")
    print("due to Unicode encoding issues with emoji characters.")
    print()
    print("Please use the following command instead:")
    print("  python run_metrics_analysis_simple.py")
    print()
    print("The simple version provides the same functionality without")
    print("Unicode encoding problems.")
    print("="*80)

if __name__ == "__main__":
    main()


