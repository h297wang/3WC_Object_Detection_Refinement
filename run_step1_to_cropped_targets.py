#!/usr/bin/env python3
"""
Step 1 to Cropped Targets - Generate Cropped Video Target Frames
===============================================================

This script generates cropped video target frames from Step 1 wrong list.
It processes the wrong_list_1 from Phase 1 Step 1 analysis and creates
cropped video segments for further analysis.

Workflow:
1. Load wrong_list_1 from Phase 1 Step 1 analysis
2. Generate cropped video segments around wrong frames
3. Create target frame visualization for cropped segments
4. Save cropped video and target frames

INPUTS:
- Wrong list from Phase 1: {model}_phase1_target_frames.txt
- Original video path
- Model path

OUTPUTS:
- Cropped video segments
- Cropped target frame images with annotations
- Cropped window coordinates CSV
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


def load_wrong_list(wrong_list_path):
    """
    Load wrong list from file.
    
    Args:
        wrong_list_path (str): Path to wrong list file
    
    Returns:
        list: List of frame numbers
    """
    if not os.path.exists(wrong_list_path):
        print(f"Warning: Wrong list file not found at {wrong_list_path}")
        return []
    
    try:
        with open(wrong_list_path, 'r') as f:
            wrong_frames = [int(line.strip()) for line in f if line.strip().isdigit()]
        print(f"Loaded {len(wrong_frames)} wrong frames from {wrong_list_path}")
        return wrong_frames
    except Exception as e:
        print(f"Error loading wrong list: {e}")
        return []


def create_cropped_video_segments(wrong_frames, video_path, output_dir, window_size=50):
    """
    Create cropped video segments around wrong frames.
    
    Args:
        wrong_frames (list): List of wrong frame numbers
        video_path (str): Path to original video
        output_dir (str): Output directory for cropped videos
        window_size (int): Number of frames before/after wrong frame
    
    Returns:
        dict: Information about cropped segments
    """
    if not wrong_frames:
        print("No wrong frames to process")
        return {}
    
    # Load video
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"Video info: {total_frames} frames, {fps} FPS")
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Group nearby wrong frames into segments
    segments = []
    current_segment = []
    
    for frame_num in sorted(wrong_frames):
        if not current_segment:
            current_segment = [frame_num]
        elif frame_num - current_segment[-1] <= window_size * 2:
            current_segment.append(frame_num)
        else:
            segments.append(current_segment)
            current_segment = [frame_num]
    
    if current_segment:
        segments.append(current_segment)
    
    print(f"Created {len(segments)} cropped segments from {len(wrong_frames)} wrong frames")
    
    # Create cropped videos for each segment
    cropped_info = {}
    for i, segment in enumerate(segments):
        start_frame = max(0, min(segment) - window_size)
        end_frame = min(total_frames - 1, max(segment) + window_size)
        
        # Set video position to start frame
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        
        # Create video writer
        output_path = os.path.join(output_dir, f"cropped_segment_{i+1:03d}.avi")
        fourcc = cv2.VideoWriter_fourcc(*'XVID')
        out = cv2.VideoWriter(output_path, fourcc, fps, (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), 
                                                        int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))))
        
        # Write frames
        for frame_idx in range(start_frame, end_frame + 1):
            ret, frame = cap.read()
            if ret:
                out.write(frame)
            else:
                break
        
        out.release()
        
        cropped_info[f"segment_{i+1}"] = {
            'output_path': output_path,
            'start_frame': start_frame,
            'end_frame': end_frame,
            'wrong_frames': segment,
            'total_frames': end_frame - start_frame + 1
        }
        
        print(f"Created segment {i+1}: frames {start_frame}-{end_frame} ({end_frame-start_frame+1} frames)")
        print(f"  Wrong frames in segment: {segment}")
        print(f"  Saved to: {output_path}")
    
    cap.release()
    return cropped_info


def run_step1_to_cropped_targets(model_name, wrong_list_path, model_path, video_path, 
                                output_base_dir="./output"):
    """
    Run Step 1 to cropped targets workflow.
    
    Args:
        model_name (str): Name of the model (e.g., "yolov5_50")
        wrong_list_path (str): Path to wrong list file
        model_path (str): Path to YOLO model
        video_path (str): Path to original video
        output_base_dir (str): Base directory for outputs
    
    Returns:
        dict: Results containing all output paths and metadata
    """
    print("="*80)
    print("STEP 1 TO CROPPED TARGETS")
    print("="*80)
    
    print(f"Model: {model_name}")
    print(f"Wrong list: {wrong_list_path}")
    print(f"Model path: {model_path}")
    print(f"Video: {video_path}")
    
    # Check if files exist
    if not os.path.exists(model_path):
        print(f"Error: Model file not found at {model_path}")
        return None
    
    if not os.path.exists(video_path):
        print(f"Error: Video file not found at {video_path}")
        return None
    
    # Create output directories
    output_dir = Path(output_base_dir)
    cropped_dir = output_dir / "cropped"
    frames_dir = output_dir / "frames"
    
    for directory in [cropped_dir, frames_dir]:
        directory.mkdir(parents=True, exist_ok=True)
    
    # ============================================================================
    # STEP 1: LOAD WRONG LIST
    # ============================================================================
    print("\n" + "="*60)
    print("STEP 1: LOADING WRONG LIST")
    print("="*60)
    
    wrong_frames = load_wrong_list(wrong_list_path)
    if not wrong_frames:
        print("No wrong frames found. Nothing to process.")
        return None
    
    print(f"Wrong frames: {wrong_frames}")
    
    # ============================================================================
    # STEP 2: CREATE CROPPED VIDEO SEGMENTS
    # ============================================================================
    print("\n" + "="*60)
    print("STEP 2: CREATING CROPPED VIDEO SEGMENTS")
    print("="*60)
    
    cropped_segments_dir = cropped_dir / f"{model_name}_cropped_segments"
    cropped_info = create_cropped_video_segments(
        wrong_frames, 
        video_path, 
        str(cropped_segments_dir),
        window_size=50
    )
    
    if not cropped_info:
        print("No cropped segments created")
        return None
    
    # ============================================================================
    # STEP 3: CREATE CROPPED WINDOW COORDINATES CSV
    # ============================================================================
    print("\n" + "="*60)
    print("STEP 3: CREATING CROPPED WINDOW COORDINATES CSV")
    print("="*60)
    
    # Create window coordinates CSV for each segment
    window_coords_data = []
    
    for segment_name, segment_info in cropped_info.items():
        start_frame = segment_info['start_frame']
        end_frame = segment_info['end_frame']
        wrong_frames_in_segment = segment_info['wrong_frames']
        
        # For each frame in the segment, record window coordinates
        for frame_idx in range(start_frame, end_frame + 1):
            # Calculate relative frame position within segment
            relative_frame = frame_idx - start_frame
            
            # For simplicity, use full video coordinates (no actual cropping)
            # In a real implementation, you would define actual crop regions
            window_coords_data.append({
                'frame': frame_idx,
                'segment': segment_name,
                'relative_frame': relative_frame,
                'x1_window': 0,  # No offset for now
                'y1_window': 0,  # No offset for now
                'x2_window': 1920,  # Full width
                'y2_window': 1080,  # Full height
                'is_wrong_frame': frame_idx in wrong_frames_in_segment
            })
    
    # Save window coordinates CSV
    window_coords_df = pd.DataFrame(window_coords_data)
    window_coords_path = cropped_dir / f"phase1_step1_analysis_{model_name}_cropped_window_xy.csv"
    window_coords_df.to_csv(window_coords_path, index=False)
    print(f"Window coordinates saved to: {window_coords_path}")
    
    # ============================================================================
    # STEP 4: CREATE TARGET FRAME VISUALIZATION
    # ============================================================================
    print("\n" + "="*60)
    print("STEP 4: CREATING TARGET FRAME VISUALIZATION")
    print("="*60)
    
    # Load video frames
    print("Loading video frames...")
    video_frames = read_video(video_path)
    total_frames = len(video_frames)
    print(f"Loaded {total_frames} video frames")
    
    # Create tracker instance
    tracker = Tracker(model_path)
    
    # Generate target frames for wrong frames
    target_frames = set(wrong_frames)
    
    # Add adjacent frames (±1) for better context
    print(f"Adding adjacent frames (±1) for better context...")
    expanded_target_frames = add_adjacent_frames(target_frames, total_frames, window=1)
    target_frame_list = sorted(list(expanded_target_frames))
    
    print(f"TARGET FRAME SUMMARY:")
    print(f"  Wrong frames: {len(wrong_frames)}")
    print(f"  Total frames (with adjacent ±1): {len(target_frame_list)}")
    print(f"  Added {len(target_frame_list) - len(wrong_frames)} additional context frames")
    if target_frame_list:
        print(f"  Frame range: {min(target_frame_list)} - {max(target_frame_list)}")
    
    # Create a simple DataFrame for visualization (with dummy detection data)
    # In a real implementation, you would load actual detection data
    viz_data = []
    for frame_idx in target_frame_list:
        viz_data.append({
            'frame': frame_idx,
            'x1': 100,  # Dummy coordinates
            'y1': 100,
            'x2': 200,
            'y2': 200,
            'conf': 0.8,
            'cx': 150,
            'cy': 150,
            'category': 'Wrong' if frame_idx in wrong_frames else 'Adjacent'
        })
    
    viz_df = pd.DataFrame(viz_data)
    
    # Save frames with detections drawn
    saved_count = 0
    output_frames_dir = None
    
    if target_frame_list:
        output_frames_dir = frames_dir / f"{model_name}_step1_to_cropped_target_frames"
        print(f"\nSaving target frames to: {output_frames_dir}")
        print("Frames will be saved with their original frame numbers (e.g., frame_0006.jpg)")
        
        saved_count = save_frames_with_frame_numbers_from_df(
            tracker=tracker,
            video_frames=video_frames,
            df=viz_df,
            target_frame_list=target_frame_list,
            output_dir=str(output_frames_dir)
        )
        
        print(f"Successfully saved {saved_count} target frames")
    else:
        print("No target frames to save")
    
    # ============================================================================
    # STEP 5: SAVE RESULTS
    # ============================================================================
    print("\n" + "="*60)
    print("STEP 5: SAVING RESULTS")
    print("="*60)
    
    # Save target frames list
    target_frames_path = cropped_dir / f"{model_name}_step1_to_cropped_target_frames.txt"
    with open(target_frames_path, 'w') as f:
        for frame_num in target_frame_list:
            f.write(f"{frame_num}\n")
    print(f"Target frames list saved to: {target_frames_path}")
    
    # ============================================================================
    # FINAL SUMMARY
    # ============================================================================
    print("\n" + "="*80)
    print("STEP 1 TO CROPPED TARGETS COMPLETE!")
    print("="*80)
    
    print("\n1. PIPELINE SUMMARY:")
    print(f"   Wrong frames processed: {len(wrong_frames)}")
    print(f"   Cropped segments created: {len(cropped_info)}")
    print(f"   Target frames identified: {len(target_frame_list)}")
    print(f"   Target frames saved: {saved_count}")
    
    print("\n2. CROPPED SEGMENTS:")
    for segment_name, segment_info in cropped_info.items():
        print(f"\n   {segment_name.upper()}:")
        print(f"     Frames: {segment_info['start_frame']}-{segment_info['end_frame']}")
        print(f"     Wrong frames: {segment_info['wrong_frames']}")
        print(f"     Output: {segment_info['output_path']}")
    
    print("\n3. OUTPUT FILES:")
    print(f"   Window coordinates: {window_coords_path}")
    print(f"   Target frames list: {target_frames_path}")
    if output_frames_dir:
        print(f"   Target frame images: {output_frames_dir}")
    
    print("\n4. NEXT STEPS:")
    print("   Use the cropped video segments for further analysis")
    print("   The window coordinates CSV can be used for coordinate transformation")
    print("   Review the target frames to verify the wrong frame identification")
    
    # Return comprehensive results
    return {
        'model_name': model_name,
        'wrong_frames': wrong_frames,
        'cropped_segments': cropped_info,
        'target_frames_identified': len(target_frame_list),
        'target_frames_drawn': saved_count,
        'target_frames_output_dir': str(output_frames_dir) if output_frames_dir else None,
        'target_frame_list': target_frame_list,
        'window_coords_path': str(window_coords_path),
        'target_frames_path': str(target_frames_path)
    }


def main():
    """Main function with example usage."""
    
    print("Football Video Analysis - Step 1 to Cropped Targets")
    print("="*80)
    
    # ============================================================================
    # CONFIGURATION - UPDATE THESE VALUES
    # ============================================================================
    
    # configuration
    model_name_list = ['yolov5_50', 'yolov5_100', 'yolov8_50', 'yolov8_100', 'yolov10_50', 'yolov10_100'] 
    video_path = "./input_video/08fd33_4.mp4"
    output_base_dir = "./output"
    
    # ============================================================================
    # EXECUTION
    # ============================================================================
    for model_name in model_name_list: 
        wrong_list_path = f"./output/data/{model_name}_phase1_target_frames.txt"
        model_path = f"./trained_models/{model_name}.pt"
        
        try:
            print("\nCONFIGURATION:")
            print(f"   Model: {model_name}")
            print(f"   Wrong list: {wrong_list_path}")
            print(f"   Model path: {model_path}")
            print(f"   Video: {video_path}")

            results = run_step1_to_cropped_targets(
                model_name=model_name,
                wrong_list_path=wrong_list_path,
                model_path=model_path,
                video_path=video_path,
                output_base_dir=output_base_dir
            )

            if results:
                print(f"\nStep 1 to cropped targets completed successfully!")
                print(f"Processed {len(results['wrong_frames'])} wrong frames")
                print(f"Created {len(results['cropped_segments'])} cropped segments")
                print(f"Identified {results['target_frames_identified']} target frames")
                print(f"Saved {results['target_frames_drawn']} drawn frames")
                if results['target_frames_output_dir']:
                    print(f"Output folder: {results['target_frames_output_dir']}")
            else:
                print("\nStep 1 to cropped targets failed. Please check the error messages above.")

        except KeyboardInterrupt:
            print("\n\nProcessing interrupted by user.")
        except Exception as e:
            print(f"\nError during processing: {str(e)}")
            import traceback
            traceback.print_exc()
            print("Please check the error details and try again.")

        print("\nStep 1 to cropped targets execution completed!")


if __name__ == "__main__":
    main()


