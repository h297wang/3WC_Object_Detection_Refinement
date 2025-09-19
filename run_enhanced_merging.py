#!/usr/bin/env python3
"""
Enhanced Merging Script
=======================

This script runs the enhanced merging process that filters both original and cropped datasets 
BEFORE merging for higher quality results.

Usage:
1. Create a YAML configuration file with your setups
2. Run: python run_enhanced_merging.py [config.yaml]
3. If no config file specified, uses 'enhanced_merging_config.yaml'
"""

import os
import sys
import yaml
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).parent))

from enhanced_detection_merger import EnhancedDetectionMerger
from trackers import Tracker
from utils import save_video, read_video


def create_enhanced_merged_video(config_name, model_path, original_video_path, 
                                enhanced_csv_path, cropped_window_csv_path, 
                                video_type="enhanced"):
    """
    Create a video showing the enhanced merged detection results using tracker.draw_frames_by_df().
    
    Args:
        config_name (str): Configuration name for file naming
        model_path (str): Path to YOLO model
        original_video_path (str): Path to original video
        enhanced_csv_path (str): Path to enhanced merged detection CSV
        cropped_window_csv_path (str): Path to cropped window CSV
        video_type (str): Type of video ("enhanced", "original_enhanced", "spatial_fp_enhanced")
    
    Returns:
        str: Path to output video or None if failed
    """
    try:
        print(f"Loading {video_type} merged data...")
        
        # Load enhanced merged dataframe and window data
        import pandas as pd
        merge_df = pd.read_csv(enhanced_csv_path)
        window_df = pd.read_csv(cropped_window_csv_path)
        
        # Read the original video
        original_video_frames = read_video(original_video_path)
        print(f"{video_type} detection records: {len(merge_df)}")
        print(f"Video frames: {len(original_video_frames)}")
        
        # Show detection statistics
        detections_count = len(merge_df[merge_df['missing'] == 0])
        print(f"Valid detections: {detections_count} ({detections_count/len(merge_df)*100:.1f}%)")
        
        # Initialize the Tracker
        print(f"Initializing tracker with model: {model_path}")
        tracker = Tracker(model_path)
        
        # Create video with enhanced merged detections
        print(f"Drawing {video_type} detections on video frames...")
        output_video_frames = tracker.draw_frames_by_df(original_video_frames, merge_df, window_df)
        
        # Determine output path based on video type
        output_dir = Path("./output/enhanced") / config_name
        output_dir.mkdir(parents=True, exist_ok=True)
        
        if video_type == "original_enhanced":
            output_video_path = output_dir / f"{config_name}_iter1_result.avi"
        elif video_type == "spatial_fp_enhanced":
            output_video_path = output_dir / f"{config_name}_iter1_result.avi"
        else:
            output_video_path = output_dir / f"{config_name}_iter1_result.avi"
        
        # Save the enhanced video
        print(f"Saving {video_type} video to: {output_video_path}")
        save_video(output_video_frames, str(output_video_path))
        print(f"{video_type} video saved successfully!")
        
        return str(output_video_path)
        
    except Exception as e:
        print(f"Error creating {video_type} video: {str(e)}")
        return None


def load_config(config_file):
    """
    Load configuration from YAML file.
    
    Args:
        config_file (str): Path to YAML configuration file
    
    Returns:
        dict: Configuration data
    """
    try:
        with open(config_file, 'r') as f:
            config = yaml.safe_load(f)
        return config
    except FileNotFoundError:
        print(f"Configuration file not found: {config_file}")
        print("Please create the configuration file or specify a valid path.")
        return None
    except yaml.YAMLError as e:
        print(f"Error parsing YAML configuration: {e}")
        return None


def validate_setup(setup, setup_idx):
    """
    Validate a single setup configuration.
    
    Args:
        setup (dict): Setup configuration
        setup_idx (int): Setup index for error reporting
    
    Returns:
        bool: True if valid, False otherwise
    """
    required_fields = [
        'name', 'model_path', 'original_df_path', 'cropped_df_path', 
        'cropped_window_csv_path', 'original_video_path'
    ]
    
    missing_fields = []
    for field in required_fields:
        if field not in setup:
            missing_fields.append(field)
    
    if missing_fields:
        print(f"Setup {setup_idx + 1} missing required fields: {missing_fields}")
        return False
    
    # Check if files exist
    file_fields = [
        ('original_df_path', 'Original detection CSV'),
        ('cropped_df_path', 'Cropped detection CSV'),
        ('cropped_window_csv_path', 'Cropped window CSV'),
        ('original_video_path', 'Original video'),
        ('model_path', 'Model file')
    ]
    
    missing_files = []
    for field, name in file_fields:
        path = setup[field]
        if not os.path.exists(path):
            missing_files.append(f"  {name}: {path}")
    
    if missing_files:
        print(f"Setup {setup_idx + 1} '{setup['name']}' missing files:")
        for missing in missing_files:
            print(missing)
        return False
    
    return True


def run_setup(setup, setup_idx, total_setups):
    """
    Run enhanced merging for a single setup.
    
    Args:
        setup (dict): Setup configuration
        setup_idx (int): Setup index
        total_setups (int): Total number of setups
    
    Returns:
        dict: Results from this setup
    """
    print(f"\n{'='*60}")
    print(f"SETUP {setup_idx + 1}/{total_setups}: {setup['name']}")
    print(f"{'='*60}")
    
    # Extract configuration
    model_path = setup['model_path']
    config_name = setup['name']
    original_df_path = setup['original_df_path']
    cropped_df_path = setup['cropped_df_path']
    cropped_window_csv_path = setup['cropped_window_csv_path']
    original_video_path = setup['original_video_path']
    
    # Wrong lists (optional)
    original_wrong_list = setup.get('original_wrong_list', [])
    cropped_wrong_list = setup.get('cropped_wrong_list', [])
    
    # Optional standard merged path for comparison
    standard_merged_path = setup.get('standard_merged_path', None)
    
    print(f"Setup Configuration:")
    print(f"  Name: {config_name}")
    print(f"  Model: {model_path}")
    print(f"  Original wrong frames: {len(original_wrong_list)}")
    print(f"  Cropped wrong frames: {len(cropped_wrong_list)}")
    if standard_merged_path:
        print(f"  Standard comparison: {standard_merged_path}")
    print()
    
    # Create enhanced merger for this setup
    merger = EnhancedDetectionMerger(model_path, setup_name=config_name)
    
    # Run complete enhanced merging
    try:
        results = merger.run_complete_enhanced_merging(
            original_df_path=original_df_path,
            cropped_df_path=cropped_df_path,
            cropped_window_csv_path=cropped_window_csv_path,
            original_video_path=original_video_path,
            original_wrong_list=original_wrong_list,
            cropped_wrong_list=cropped_wrong_list,
            config_name=config_name,
            compare_with_standard=standard_merged_path
        )
        
        # Create additional videos if not already created by the merger
        enhanced_video_path_out = results.get('enhanced_video_path')
        if not enhanced_video_path_out:
            print(f"\nCreating enhanced merged detection video...")
            enhanced_video_path_out = create_enhanced_merged_video(
                config_name=config_name,
                model_path=model_path,
                original_video_path=original_video_path,
                enhanced_csv_path=results['enhanced_results']['output_path'],
                cropped_window_csv_path=cropped_window_csv_path,
                video_type="enhanced"
            )
            results['enhanced_video_path'] = enhanced_video_path_out
        
        # Print setup summary
        merger.print_enhanced_merging_summary(results)
        
        print(f"\nSetup '{config_name}' completed successfully!")
        print(f"  Enhanced CSV: {results['enhanced_results']['output_path']}")
        if enhanced_video_path_out:
            print(f"  Enhanced video: {enhanced_video_path_out}")
        
        return {
            'setup_name': config_name,
            'status': 'success',
            'results': results
        }
        
    except Exception as e:
        print(f"\nError in setup '{config_name}': {str(e)}")
        print("Continuing with next setup...")
        return {
            'setup_name': config_name,
            'status': 'failed',
            'error': str(e)
        }


def run_enhanced_merging_pipeline(config_file="enhanced_merging_config.yaml"):
    """
    Run the complete enhanced merging pipeline for all setups in config file.
    
    Args:
        config_file (str): Path to YAML configuration file
    """
    print(f"ENHANCED DETECTION MERGING PIPELINE")
    print("="*60)
    
    # Load configuration
    print(f"Loading configuration from: {config_file}")
    config = load_config(config_file)
    if config is None:
        return
    
    # Validate configuration structure
    if 'setups' not in config:
        print(f"Configuration file must contain 'setups' section")
        return
    
    setups = config['setups']
    if not setups:
        print(f"No setups found in configuration file")
        return
    
    print(f"Found {len(setups)} setup(s) to process")
    
    # Validate all setups first
    print("\nValidating all setups...")
    valid_setups = []
    for i, setup in enumerate(setups):
        if validate_setup(setup, i):
            valid_setups.append(setup)
            print(f"  Setup {i + 1}: {setup['name']}")
        else:
            print(f"  Setup {i + 1}: {setup.get('name', 'Unknown')} - SKIPPED")
    
    if not valid_setups:
        print("\nNo valid setups found. Please check your configuration file.")
        return
    
    print(f"\nProcessing {len(valid_setups)} valid setup(s)...")
    
    # Process each valid setup
    all_results = []
    for i, setup in enumerate(valid_setups):
        setup_result = run_setup(setup, i, len(valid_setups))
        all_results.append(setup_result)
    
    # Print final summary
    print("\n" + "="*60)
    print("FINAL SUMMARY")
    print("="*60)
    
    successful_setups = [r for r in all_results if r['status'] == 'success']
    failed_setups = [r for r in all_results if r['status'] == 'failed']
    
    print(f"Successful setups: {len(successful_setups)}")
    for result in successful_setups:
        print(f"  - {result['setup_name']}")
    
    if failed_setups:
        print(f"\nFailed setups: {len(failed_setups)}")
        for result in failed_setups:
            print(f"  - {result['setup_name']}: {result['error']}")
    
    print(f"\nAll enhanced results saved to: ./output/enhanced/")
    print(f"Each setup has its own subdirectory:")
    for setup in valid_setups:
        print(f"  - {setup['name']}: ./output/enhanced/{setup['name']}/")
    
    print("="*60)


def create_example_config():
    """Create an example YAML configuration file."""
    example_config = {
        'setups': [
            {
                'name': 'yolov8n_setup',
                'model_path': 'yolov8n.pt',
                'original_df_path': './output/data/phase1_step1_analysis_yolov8n_modified_merged.csv',
                'cropped_df_path': './output/data/step1_to_cropped_yolov8n_20241215_143500_cropped_speed_score.csv',
                'cropped_window_csv_path': './output/cropped/phase1_step1_analysis_yolov8n_cropped_window_xy.csv',
                'original_video_path': './input_video/08fd33_4.mp4',
                'original_wrong_list': [26, 27, 28, 29, 30, 31, 32, 34, 35, 36, 37, 38, 489, 518, 569, 595, 596, 648, 649, 737],
                'cropped_wrong_list': [10, 15, 23, 45, 67, 89, 112, 134, 156, 178],
                'standard_merged_path': './output/merged/yolov8n_standard_merged_detection_result.csv'
            },
            {
                'name': 'yolov8l_setup',
                'model_path': 'yolov8l.pt',
                'original_df_path': './output/data/phase1_step1_analysis_yolov8l_modified_merged.csv',
                'cropped_df_path': './output/data/step1_to_cropped_yolov8l_20241215_150000_cropped_speed_score.csv',
                'cropped_window_csv_path': './output/cropped/phase1_step1_analysis_yolov8l_cropped_window_xy.csv',
                'original_video_path': './input_video/08fd33_4.mp4',
                'original_wrong_list': [25, 30, 177, 178, 179, 181, 186, 236, 237, 238, 239, 409, 473, 475, 503, 539, 544],
                'cropped_wrong_list': [8, 12, 29, 41, 63, 85, 107, 129, 151, 173]
            },
            {
                'name': 'best_model_setup',
                'model_path': 'models/best.pt',
                'original_df_path': './output/data/phase1_step1_analysis_best_modified_merged.csv',
                'cropped_df_path': './output/data/step1_to_cropped_best_20241215_140000_cropped_speed_score.csv',
                'cropped_window_csv_path': './output/cropped/phase1_step1_analysis_best_cropped_window_xy.csv',
                'original_video_path': './input_video/08fd33_4.mp4',
                'original_wrong_list': [6, 409, 475, 476, 514, 579, 581, 712, 736, 737, 738, 748, 749],
                'cropped_wrong_list': [5, 18, 32, 56, 78, 91, 115, 138, 162, 185]
            }
        ]
    }
    
    config_file = 'enhanced_merging_config.yaml'
    with open(config_file, 'w') as f:
        yaml.dump(example_config, f, default_flow_style=False, indent=2)
    
    print(f"Example configuration file created: {config_file}")
    print(f"Please update the file paths and wrong_lists with your actual data.")


def print_usage_instructions():
    """Print instructions for using this script."""
    print("\n" + "="*60)
    print("ENHANCED MERGING USAGE INSTRUCTIONS")
    print("="*60)
    
    print("\nYAML CONFIGURATION FILE:")
    print("The script uses a YAML configuration file with the following structure:")
    print("""
setups:
  - name: "setup_name"                    # Unique name for this setup
    model_path: "path/to/model.pt"        # YOLO model path
    original_df_path: "path/to/original.csv"      # Original detection CSV
    cropped_df_path: "path/to/cropped.csv"        # Cropped detection CSV
    cropped_window_csv_path: "path/to/window.csv" # Cropped window CSV
    original_video_path: "path/to/video.mp4"      # Original video file
    original_wrong_list: [1, 2, 3, ...]          # wrong_list_1 (optional)
    cropped_wrong_list: [4, 5, 6, ...]           # wrong_list_2 (optional)
    standard_merged_path: "path/to/standard.csv"  # For comparison (optional)
""")
    
    print("\nBEFORE RUNNING:")
    print("1. Ensure you have completed Steps 1-3 of the pipeline for each model:")
    print(f"   - Step 1: Original detection and clustering")
    print(f"   - Step 2: Process wrong_list_1 and crop video")
    print(f"   - Step 3: Cropped detection and clustering")
    
    print("\n2. Have your wrong_lists ready for each setup:")
    print(f"   - wrong_list_1: From original detection analysis")
    print(f"   - wrong_list_2: From cropped detection analysis")
    
    print("\n3. Create or update the YAML configuration file")
    
    print("\nTO RUN:")
    print(f"   python run_enhanced_merging.py [config.yaml]")
    print(f"   python run_enhanced_merging.py --create-example  # Create example config")
    print(f"   python run_enhanced_merging.py --help           # Show this help")
    
    print("\nWHAT YOU'LL GET FOR EACH SETUP:")
    print(f"Enhanced Merged Method:")
    print(f"  - Enhanced merged detection CSV (TP-priority with spatial FP filtering)")
    print(f"  - Enhanced merged detection video")
    print(f"  - Comprehensive statistics and quality metrics")
    
    print("\nBENEFITS OF ENHANCED APPROACH:")
    print(f"  - Processes multiple model setups in one run")
    print(f"  - Filters both original AND cropped datasets before merging")
    print(f"  - TP-priority merging with spatial FP filtering")
    print(f"  - Spatial FP filtering uses coordinate-based false positive detection")
    print(f"  - Conservative approach: eliminates detections near known FPs")
    print(f"  - Temporal FP analysis: considers FPs in ±5 frame window")
    print(f"  - Quality vs quantity trade-off analysis")
    print(f"  - Prevents false positives from contaminating final results")
    print(f"  - Provides systematic quality control across all models")
    
    print("\nSPATIAL FP FILTERING LOGIC:")
    print(f"  - Direct FP Check: If FP exists at frame i, check distance < 10 pixels")
    print(f"  - Temporal FP Check: Check nearby FPs in frames [i-5, i+5]")
    print(f"  - Decision Matrix:")
    print(f"    • Both detections near FP → Eliminate both (conservative)")
    print(f"    • One detection near FP → Choose the other")
    print(f"    • No FP concerns → Use speed_diff logic (fallback)")
    
    print("="*60)


if __name__ == "__main__":
    print("Enhanced Detection Merging Script")
    print("======================================\n")
    
    # Parse command line arguments
    config_file = None
    create_example = False
    show_help = False
    
    # Filter out Jupyter kernel arguments and process valid arguments
    valid_args = []
    for arg in sys.argv[1:]:
        if arg.startswith('--f=') or 'kernel-' in arg:  # Skip Jupyter kernel arguments
            continue
        valid_args.append(arg)
    
    # Process valid arguments
    for arg in valid_args:
        if arg in ['-h', '--help', 'help']:
            show_help = True
        elif arg in ['--create-example', '-e']:
            create_example = True
        elif arg.endswith('.yaml') or arg.endswith('.yml'):
            config_file = arg
        else:
            # Treat as config file if it doesn't match other patterns
            config_file = arg
    
    # Execute based on parsed arguments
    if show_help:
        print_usage_instructions()
    elif create_example:
        create_example_config()
    elif config_file:
        if not os.path.exists(config_file):
            print(f"Configuration file not found: {config_file}")
            print("Use --create-example to create an example configuration.")
        else:
            run_enhanced_merging_pipeline(config_file)
    else:
        # Use default config file
        default_config = "enhanced_merging_config.yaml"
        if not os.path.exists(default_config):
            print(f"Default configuration file not found: {default_config}")
            print("Creating example configuration file...")
            create_example_config()
            print("\nPlease update the configuration file and run again.")
        else:
            run_enhanced_merging_pipeline(default_config)