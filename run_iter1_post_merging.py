#!/usr/bin/env python3
"""
Iter1 Post-Merging Cluster Building
===================================

This script builds clusters for the iter1 post-merging phase using only the "Fringe" 
frames from the enhanced merging results, while treating TP(Core) and TP(Outside) 
frames as fixed/validated.

Workflow:
1. Load enhanced merging results from iter1
2. Build 2 clusters (speed_score and speed_diff) on Fringe frames only
3. Generate target frames for manual FP filtering
4. Create target frame visualization
5. Save results with proper naming

INPUTS:
- Enhanced merging CSV from iter1: {setup_name}_iter1_merged_result_df.csv
- Original video path
- Model path

OUTPUTS:
- Clustered results: {setup_name}_iter1_post_merging_cluster_result_df.csv
- Target frames list: {setup_name}_iter1_post_merging_target_frames.txt
- Target frame images with annotations
- Cluster visualizations
"""

import os
import sys
import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime

# Add project root to path
sys.path.append(str(Path(__file__).parent))

from trackers import Tracker
from utils import read_video, add_adjacent_frames, identify_target_frames_from_clusters, save_frames_to_folder


def save_frames_with_frame_numbers_from_df(tracker, video_frames, df, target_frame_list, output_dir):
    """
    Save frames with detections drawn using DataFrame and name them with original frame numbers.
    
    Args:
        tracker: Tracker instance
        video_frames: List of video frames
        df: DataFrame with detection data
        target_frame_list: List of frame indices to save
        output_dir: Output directory path
    
    Returns:
        int: Number of frames saved
    """
    if not target_frame_list:
        return 0
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Draw frames with detections using DataFrame
    drawn_frames = tracker.draw_target_frames_with_df(video_frames, df, target_frame_list)
    
    # Save frames with original frame numbers as filenames
    saved_count = 0
    for i, frame_idx in enumerate(target_frame_list):
        if i < len(drawn_frames):
            frame = drawn_frames[i]
            # Name with original frame number (e.g., frame_0006.jpg)
            filename = f"frame_{frame_idx:04d}.jpg"
            filepath = os.path.join(output_dir, filename)
            
            # Save frame
            success = cv2.imwrite(filepath, frame)
            if success:
                saved_count += 1
            else:
                print(f"Warning: Failed to save frame {filename}")
    
    return saved_count


def run_iter1_post_merging_clustering(setup_name, enhanced_merging_csv_path, model_path, video_path, 
                                     output_base_dir="./output"):
    """
    Run iter1 post-merging clustering workflow.
    
    Args:
        setup_name (str): Name of the setup (e.g., "yolov5_50")
        enhanced_merging_csv_path (str): Path to enhanced merging CSV from iter1
        model_path (str): Path to YOLO model
        video_path (str): Path to original video
        output_base_dir (str): Base directory for outputs
    
    Returns:
        dict: Results containing all output paths and metadata
    """
    print("="*80)
    print("ITER1 POST-MERGING CLUSTER BUILDING")
    print("="*80)
    
    print(f"Setup: {setup_name}")
    print(f"Enhanced merging CSV: {enhanced_merging_csv_path}")
    print(f"Model: {model_path}")
    print(f"Video: {video_path}")
    
    # Check if files exist
    if not os.path.exists(enhanced_merging_csv_path):
        print(f"Error: Enhanced merging CSV not found at {enhanced_merging_csv_path}")
        return None
    
    if not os.path.exists(model_path):
        print(f"Error: Model file not found at {model_path}")
        return None
    
    if not os.path.exists(video_path):
        print(f"Error: Video file not found at {video_path}")
        return None
    
    # Create output directories
    output_dir = Path(output_base_dir)
    data_dir = output_dir / "data"
    frames_dir = output_dir / "frames"
    
    for directory in [data_dir, frames_dir]:
        directory.mkdir(parents=True, exist_ok=True)
    
    # ============================================================================
    # STEP 1: LOAD ENHANCED MERGING RESULTS
    # ============================================================================
    print("\n" + "="*60)
    print("STEP 1: LOADING ENHANCED MERGING RESULTS")
    print("="*60)
    
    print(f"Loading enhanced merging results from: {enhanced_merging_csv_path}")
    df_iter1_merged = pd.read_csv(enhanced_merging_csv_path)
    
    print(f"Loaded {len(df_iter1_merged)} frames")
    print(f"Columns: {list(df_iter1_merged.columns)}")
    
    # Check required columns
    required_columns = ['frame', 'x1', 'y1', 'x2', 'y2', 'conf', 'cx', 'cy', 'category']
    missing_columns = [col for col in required_columns if col not in df_iter1_merged.columns]
    if missing_columns:
        print(f"Error: Missing required columns: {missing_columns}")
        return None
    
    # Analyze the data
    category_counts = df_iter1_merged['category'].value_counts()
    print(f"\nCategory distribution:")
    for category, count in category_counts.items():
        print(f"  {category}: {count} frames")
    
    # ============================================================================
    # STEP 2: BUILD CLUSTERS ON FRINGE FRAMES ONLY
    # ============================================================================
    print("\n" + "="*60)
    print("STEP 2: BUILDING CLUSTERS ON FRINGE FRAMES ONLY")
    print("="*60)
    
    # Create tracker instance
    tracker = Tracker(model_path)
    
    # Build 2 clusters with cluster_scores=['speed_score', 'speed_diff']
    clustering_results = {}
    cluster_scores = ['speed_score', 'speed_diff']
    
    for cluster_score in cluster_scores:
        print(f"\nBuilding {cluster_score} clusters...")
        
        # Apply clustering to Fringe frames only using tp_exists=True
        df_clustered, t_core, t_fringe = tracker.three_way_cluster_df(
            df_iter1_merged, 
            core_pct=10, 
            fringe_pct=90, 
            score=cluster_score, 
            tp_exists=True
        )
        
        # Store results
        clustering_results[cluster_score] = {
            'df': df_clustered,
            't_core': t_core,
            't_fringe': t_fringe,
            'metadata': {
                'cluster_score': cluster_score,
                'core_pct': 10,
                'fringe_pct': 90,
                'outside_frames': len(df_clustered[df_clustered['category'] == 'Outside']),
                'core_frames': len(df_clustered[df_clustered['category'] == 'Core']),
                'fringe_frames': len(df_clustered[df_clustered['category'] == 'Fringe']),
            }
        }
        
        print(f"{cluster_score} clustering completed")
        print(f"  Core threshold: {t_core:.3f}")
        print(f"  Fringe threshold: {t_fringe:.3f}")
        print(f"  Outside frames: {clustering_results[cluster_score]['metadata']['outside_frames']}")
        print(f"  Core frames: {clustering_results[cluster_score]['metadata']['core_frames']}")
        print(f"  Fringe frames: {clustering_results[cluster_score]['metadata']['fringe_frames']}")
    
    # ============================================================================
    # STEP 3: GENERATE TARGET FRAMES FOR MANUAL FP FILTERING
    # ============================================================================
    print("\n" + "="*60)
    print("STEP 3: GENERATING TARGET FRAMES FOR MANUAL FP FILTERING")
    print("="*60)
    
    # Load video frames to get total frame count
    print("Loading video frames...")
    video_frames = read_video(video_path)
    total_frames = len(video_frames)
    print(f"Loaded {total_frames} video frames")
    
    # Generate target frames using inline code (similar to run_phase1_steps_1_only.py)
    target_frames = set()
    
    # Collect target frames from each clustering result
    for cluster_score, cluster_result in clustering_results.items():
        df = cluster_result['df']
        priority_frames = identify_target_frames_from_clusters(
            df, 
            priority_categories=['Outside', 'Core'],
            expand_neighbors=False,  # We'll handle expansion separately
            video_length=total_frames
        )
        target_frames.update(priority_frames)
        print(f"Added {len(priority_frames)} frames from {cluster_score} clusters")
    
    # Add adjacent frames (±1) for better context
    print(f"\nPriority frames identified: {len(target_frames)}")
    print("Adding adjacent frames (±1) for better context...")
    
    # Expand target frames to include adjacent frames
    expanded_target_frames = add_adjacent_frames(target_frames, total_frames, window=1)
    target_frame_list = sorted(list(expanded_target_frames))
    
    print(f"TARGET FRAME SUMMARY:")
    print(f"  Priority frames: {len(target_frames)}")
    print(f"  Total frames (with adjacent ±1): {len(target_frame_list)}")
    print(f"  Added {len(target_frame_list) - len(target_frames)} additional context frames")
    if target_frame_list:
        print(f"  Frame range: {min(target_frame_list)} - {max(target_frame_list)}")
    
    # ============================================================================
    # STEP 4: CREATE TARGET FRAME VISUALIZATION
    # ============================================================================
    print("\n" + "="*60)
    print("STEP 4: CREATING TARGET FRAME VISUALIZATION")
    print("="*60)
    
    saved_count = 0
    output_frames_dir = None
    
    if target_frame_list:
        # Use the final clustered DataFrame for visualization
        final_df = clustering_results['speed_score']['df']  # Use speed_score as primary
        
        # Save frames to output folder with original frame numbers
        output_frames_dir = frames_dir / f"{setup_name}_iter1_post_merging_target_frames"
        print(f"\nSaving target frames to: {output_frames_dir}")
        print("Frames will be saved with their original frame numbers (e.g., frame_0006.jpg)")
        
        # Save frames with detections drawn
        saved_count = save_frames_with_frame_numbers_from_df(
            tracker=tracker,
            video_frames=video_frames,
            df=final_df,
            target_frame_list=target_frame_list,
            output_dir=str(output_frames_dir)
        )
        
        print(f"Successfully saved {saved_count} target frames")
    else:
        print("No target frames identified from clustering results.")
    
    # ============================================================================
    # STEP 5: SAVE RESULTS
    # ============================================================================
    print("\n" + "="*60)
    print("STEP 5: SAVING RESULTS")
    print("="*60)
    
    # Save final clustered DataFrame
    final_df_path = data_dir / f"{setup_name}_iter1_post_merging_cluster_result_df.csv"
    final_df.to_csv(final_df_path, index=False)
    print(f"Final clustered DataFrame saved to: {final_df_path}")
    
    # Save target frames list
    target_frames_path = data_dir / f"{setup_name}_iter1_post_merging_target_frames.txt"
    with open(target_frames_path, 'w') as f:
        for frame_num in target_frame_list:
            f.write(f"{frame_num}\n")
    print(f"Target frames list saved to: {target_frames_path}")
    
    # ============================================================================
    # FINAL SUMMARY
    # ============================================================================
    print("\n" + "="*80)
    print("ITER1 POST-MERGING CLUSTERING COMPLETE!")
    print("="*80)
    
    print("\n1. PIPELINE SUMMARY:")
    print(f"   Input enhanced merging frames: {len(df_iter1_merged)}")
    print(f"   Clusters built: {', '.join(cluster_scores)}")
    print(f"   Target frames identified: {len(target_frame_list)}")
    print(f"   Target frames saved: {saved_count}")
    
    print("\n2. CLUSTERING RESULTS:")
    for cluster_score, cluster_result in clustering_results.items():
        metadata = cluster_result['metadata']
        print(f"\n   {cluster_score.upper()} CLUSTERING:")
        print(f"     Core frames: {metadata['core_frames']}")
        print(f"     Fringe frames: {metadata['fringe_frames']}")
        print(f"     Outside frames: {metadata['outside_frames']}")
        print(f"     Thresholds: Core={cluster_result['t_core']:.3f}, Fringe={cluster_result['t_fringe']:.3f}")
    
    print("\n3. PRIORITY FOR FP IDENTIFICATION:")
    print("   OUTSIDE frames: Low confidence detections - likely contain false positives")
    print("   CORE frames: High confidence detections - check for any obvious errors")
    print("   Focus on frames with unusual ball positions or multiple detections")
    print("   Adjacent frames (±1) provide temporal context for better analysis")
    
    if output_frames_dir:
        print("\n4. VISUAL VERIFICATION:")
        print("   Target frames (priority + adjacent ±1) have been drawn and saved")
        print(f"   Location: {output_frames_dir}")
        print("   Each frame is named with its original frame number (e.g., frame_0006.jpg)")
        print("   Includes adjacent frames around priority frames for temporal context")
    
    print("\n5. NEXT STEPS:")
    print("   Review the saved target frames to identify false positives")
    print("   Create a new wrong_list with frame numbers of incorrect detections")
    print("   Use the new wrong_list for the next iteration or final refinement")
    
    # Return comprehensive results
    return {
        'setup_name': setup_name,
        'input_frames': len(df_iter1_merged),
        'clustering_results': clustering_results,
        'target_frames_identified': len(target_frame_list),
        'target_frames_drawn': saved_count,
        'target_frames_output_dir': str(output_frames_dir) if output_frames_dir else None,
        'target_frame_list': target_frame_list,
        'final_df_path': str(final_df_path),
        'target_frames_path': str(target_frames_path)
    }


def main():
    """Main function with example usage."""
    
    print("Football Video Analysis - Iter1 Post-Merging Clustering")
    print("="*80)
    
    # ============================================================================
    # CONFIGURATION - UPDATE THESE VALUES
    # ============================================================================
    
    # configuration
    setup_name_list = ['yolov5_50', 'yolov5_100', 'yolov8_50', 'yolov8_100', 'yolov10_50', 'yolov10_100'] 
    video_path = "./input_video/08fd33_4.mp4"
    output_base_dir = "./output"
    
    # ============================================================================
    # EXECUTION
    # ============================================================================
    for setup_name in setup_name_list: 
        enhanced_merging_csv_path = f"./output/enhanced/{setup_name}/{setup_name}_iter1_merged_result_df.csv"
        model_path = f"./trained_models/{setup_name}.pt"
        
        try:
            print("\nCONFIGURATION:")
            print(f"   Setup: {setup_name}")
            print(f"   Enhanced merging CSV: {enhanced_merging_csv_path}")
            print(f"   Model: {model_path}")
            print(f"   Video: {video_path}")

            results = run_iter1_post_merging_clustering(
                setup_name=setup_name,
                enhanced_merging_csv_path=enhanced_merging_csv_path,
                model_path=model_path,
                video_path=video_path,
                output_base_dir=output_base_dir
            )

            if results:
                print(f"\nIter1 post-merging clustering completed successfully!")
                print(f"Processed {results['input_frames']} input frames")
                print(f"Identified {results['target_frames_identified']} target frames")
                print(f"Saved {results['target_frames_drawn']} drawn frames")
                if results['target_frames_output_dir']:
                    print(f"Output folder: {results['target_frames_output_dir']}")
            else:
                print("\nIter1 post-merging clustering failed. Please check the error messages above.")

        except KeyboardInterrupt:
            print("\n\nClustering interrupted by user.")
        except Exception as e:
            print(f"\nError during clustering execution: {str(e)}")
            import traceback
            traceback.print_exc()
            print("Please check the error details and try again.")

        print("\nIter1 post-merging clustering execution completed!")


if __name__ == "__main__":
    main()