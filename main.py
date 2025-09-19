#!/usr/bin/env python3
"""
Main Entry Point
===============

This is the main entry point for the football video analysis pipeline.
It provides a command-line interface to run different parts of the analysis pipeline.

Usage:
    python main.py [command] [options]

Commands:
    - phase1: Run Phase 1 clustering analysis
    - enhanced: Run enhanced merging
    - metrics: Run metrics analysis
    - iter1: Run iter1 post-merging clustering
    - help: Show this help message
"""

import os
import sys
import argparse
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).parent))


def run_phase1_clustering():
    """Run Phase 1 clustering analysis."""
    print("Running Phase 1 clustering analysis...")
    try:
        from run_phase1_steps_1_only import main as phase1_main
        phase1_main()
    except ImportError as e:
        print(f"Error importing Phase 1 module: {e}")
        print("Please ensure run_phase1_steps_1_only.py is available")


def run_enhanced_merging():
    """Run enhanced merging analysis."""
    print("Running enhanced merging analysis...")
    try:
        from run_enhanced_merging import run_enhanced_merging_pipeline
        run_enhanced_merging_pipeline()
    except ImportError as e:
        print(f"Error importing enhanced merging module: {e}")
        print("Please ensure run_enhanced_merging.py is available")


def run_metrics_analysis():
    """Run metrics analysis."""
    print("Running metrics analysis...")
    try:
        from run_metrics_analysis_simple import main as metrics_main
        metrics_main()
    except ImportError as e:
        print(f"Error importing metrics module: {e}")
        print("Please ensure run_metrics_analysis_simple.py is available")


def run_iter1_post_merging():
    """Run iter1 post-merging clustering."""
    print("Running iter1 post-merging clustering...")
    try:
        from run_iter1_post_merging import main as iter1_main
        iter1_main()
    except ImportError as e:
        print(f"Error importing iter1 module: {e}")
        print("Please ensure run_iter1_post_merging.py is available")


def show_help():
    """Show help message."""
    print("="*80)
    print("FOOTBALL VIDEO ANALYSIS PIPELINE")
    print("="*80)
    print()
    print("Available commands:")
    print("  phase1     - Run Phase 1 clustering analysis")
    print("  enhanced   - Run enhanced merging analysis")
    print("  metrics    - Run comprehensive metrics analysis")
    print("  iter1      - Run iter1 post-merging clustering")
    print("  help       - Show this help message")
    print()
    print("Usage examples:")
    print("  python main.py phase1")
    print("  python main.py enhanced")
    print("  python main.py metrics")
    print("  python main.py iter1")
    print()
    print("For more detailed information about each command, run:")
    print("  python main.py [command] --help")
    print("="*80)


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description='Football Video Analysis Pipeline')
    parser.add_argument('command', nargs='?', default='help',
                       choices=['phase1', 'enhanced', 'metrics', 'iter1', 'help'],
                       help='Command to run')
    
    args = parser.parse_args()
    
    if args.command == 'phase1':
        run_phase1_clustering()
    elif args.command == 'enhanced':
        run_enhanced_merging()
    elif args.command == 'metrics':
        run_metrics_analysis()
    elif args.command == 'iter1':
        run_iter1_post_merging()
    else:
        show_help()


if __name__ == "__main__":
    main()


