#!/usr/bin/env python3
"""
YOLO Inference Module
====================

This module provides YOLO model inference capabilities for football video analysis.
It includes functions for running inference on video frames, processing detection results,
and managing YOLO model operations.

Key Features:
- YOLO model loading and inference
- Detection result processing
- Video frame analysis
- Confidence filtering and post-processing
"""

import os
import sys
import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from typing import List, Dict, Tuple, Optional

# Add project root to path
sys.path.append(str(Path(__file__).parent))


class YOLOInference:
    """
    YOLO inference class for football video analysis.
    """
    
    def __init__(self, model_path: str, confidence_threshold: float = 0.5):
        """
        Initialize YOLO inference.
        
        Args:
            model_path (str): Path to YOLO model file
            confidence_threshold (float): Confidence threshold for detections
        """
        self.model_path = model_path
        self.confidence_threshold = confidence_threshold
        self.model = None
        self._load_model()
    
    def _load_model(self):
        """Load the YOLO model."""
        try:
            import ultralytics
            self.model = ultralytics.YOLO(self.model_path)
            print(f"Loaded YOLO model: {self.model_path}")
        except ImportError:
            print("Warning: ultralytics not available. Please install with: pip install ultralytics")
        except Exception as e:
            print(f"Error loading YOLO model: {e}")
    
    def run_inference_on_frame(self, frame: np.ndarray) -> List[Dict]:
        """
        Run inference on a single frame.
        
        Args:
            frame (np.ndarray): Input frame
            
        Returns:
            list: List of detection dictionaries
        """
        if self.model is None:
            print("Warning: Model not loaded")
            return []
        
        try:
            # Run inference
            results = self.model(frame, conf=self.confidence_threshold)
            
            detections = []
            for result in results:
                boxes = result.boxes
                if boxes is not None:
                    for box in boxes:
                        # Extract detection information
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        confidence = box.conf[0].cpu().numpy()
                        class_id = int(box.cls[0].cpu().numpy())
                        
                        detection = {
                            'x1': float(x1),
                            'y1': float(y1),
                            'x2': float(x2),
                            'y2': float(y2),
                            'conf': float(confidence),
                            'class_id': class_id,
                            'cx': float((x1 + x2) / 2),
                            'cy': float((y1 + y2) / 2)
                        }
                        detections.append(detection)
            
            return detections
            
        except Exception as e:
            print(f"Error during inference: {e}")
            return []
    
    def run_inference_on_video(self, video_path: str, output_path: Optional[str] = None) -> pd.DataFrame:
        """
        Run inference on entire video and return results as DataFrame.
        
        Args:
            video_path (str): Path to input video
            output_path (str): Optional path to save results CSV
            
        Returns:
            pd.DataFrame: Detection results
        """
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video file not found: {video_path}")
        
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")
        
        all_detections = []
        frame_count = 0
        
        print(f"Running inference on video: {video_path}")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Run inference on frame
            detections = self.run_inference_on_frame(frame)
            
            # Add frame information
            for detection in detections:
                detection['frame'] = frame_count
                all_detections.append(detection)
            
            frame_count += 1
            
            # Progress indicator
            if frame_count % 100 == 0:
                print(f"Processed {frame_count} frames...")
        
        cap.release()
        print(f"Inference completed. Processed {frame_count} frames, found {len(all_detections)} detections")
        
        # Convert to DataFrame
        if all_detections:
            df = pd.DataFrame(all_detections)
            
            # Add missing flag
            df['missing'] = 0
            
            # Save results if output path provided
            if output_path:
                df.to_csv(output_path, index=False)
                print(f"Results saved to: {output_path}")
            
            return df
        else:
            # Return empty DataFrame with proper structure
            empty_df = pd.DataFrame(columns=['frame', 'x1', 'y1', 'x2', 'y2', 'conf', 'class_id', 'cx', 'cy', 'missing'])
            return empty_df
    
    def filter_detections_by_confidence(self, detections: List[Dict], 
                                      min_confidence: float = None) -> List[Dict]:
        """
        Filter detections by confidence threshold.
        
        Args:
            detections (list): List of detection dictionaries
            min_confidence (float): Minimum confidence threshold
            
        Returns:
            list: Filtered detections
        """
        if min_confidence is None:
            min_confidence = self.confidence_threshold
        
        filtered_detections = [
            det for det in detections 
            if det['conf'] >= min_confidence
        ]
        
        return filtered_detections
    
    def draw_detections_on_frame(self, frame: np.ndarray, detections: List[Dict]) -> np.ndarray:
        """
        Draw detections on frame.
        
        Args:
            frame (np.ndarray): Input frame
            detections (list): List of detection dictionaries
            
        Returns:
            np.ndarray: Frame with drawn detections
        """
        drawn_frame = frame.copy()
        
        for detection in detections:
            x1, y1, x2, y2 = int(detection['x1']), int(detection['y1']), int(detection['x2']), int(detection['y2'])
            conf = detection['conf']
            
            # Draw bounding box
            cv2.rectangle(drawn_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Draw confidence
            label = f"Ball: {conf:.2f}"
            cv2.putText(drawn_frame, label, (x1, y1 - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            
            # Draw center point
            cx, cy = int(detection['cx']), int(detection['cy'])
            cv2.circle(drawn_frame, (cx, cy), 3, (0, 255, 0), -1)
        
        return drawn_frame
    
    def get_model_info(self) -> Dict:
        """
        Get information about the loaded model.
        
        Returns:
            dict: Model information
        """
        if self.model is None:
            return {'error': 'Model not loaded'}
        
        try:
            info = {
                'model_path': self.model_path,
                'confidence_threshold': self.confidence_threshold,
                'model_type': type(self.model).__name__,
                'num_classes': len(self.model.names) if hasattr(self.model, 'names') else 'Unknown'
            }
            return info
        except Exception as e:
            return {'error': f'Could not get model info: {e}'}


def run_inference_on_video(model_path: str, video_path: str, 
                          output_path: str, confidence_threshold: float = 0.5):
    """
    Run YOLO inference on a video file.
    
    Args:
        model_path (str): Path to YOLO model
        video_path (str): Path to input video
        output_path (str): Path to save results CSV
        confidence_threshold (float): Confidence threshold
    """
    print("="*80)
    print("YOLO INFERENCE ON VIDEO")
    print("="*80)
    
    print(f"Model: {model_path}")
    print(f"Video: {video_path}")
    print(f"Output: {output_path}")
    print(f"Confidence threshold: {confidence_threshold}")
    
    # Initialize inference
    yolo_inference = YOLOInference(model_path, confidence_threshold)
    
    # Run inference
    results_df = yolo_inference.run_inference_on_video(video_path, output_path)
    
    print(f"\nInference completed!")
    print(f"Total detections: {len(results_df)}")
    if len(results_df) > 0:
        print(f"Confidence range: {results_df['conf'].min():.3f} - {results_df['conf'].max():.3f}")
        print(f"Frame range: {results_df['frame'].min()} - {results_df['frame'].max()}")
    
    return results_df


def main():
    """Main function for YOLO inference."""
    print("YOLO Inference Module")
    print("="*40)
    
    # Example usage
    model_path = "./trained_models/yolov5_50.pt"
    video_path = "./input_video/08fd33_4.mp4"
    output_path = "./output/yolo_inference_results.csv"
    
    if os.path.exists(model_path) and os.path.exists(video_path):
        try:
            results_df = run_inference_on_video(model_path, video_path, output_path)
            print(f"\nResults saved to: {output_path}")
        except Exception as e:
            print(f"Error during inference: {e}")
    else:
        print("Required files not found:")
        if not os.path.exists(model_path):
            print(f"  Model: {model_path}")
        if not os.path.exists(video_path):
            print(f"  Video: {video_path}")


if __name__ == "__main__":
    main()


