# Football Video Analysis Pipeline - Full Run with 2 Iterations

This project provides a comprehensive pipeline for analyzing football videos to detect and track the ball, with multiple refinement iterations for optimal results.

## 🎯 Overview

The pipeline consists of **3 main phases**:

1. **Initial 5-Step Pipeline**: Basic detection, clustering, and analysis
2. **First Iteration Refinement**: Refine detections based on manual review
3. **Second Iteration Cropping**: Use smaller windows (480x270) for focused analysis

## 🏗️ Architecture

```
Pipeline Coordinator
├── GeneralClusterBuilder (Step 1)
├── ClusterComparisonAnalyzer (Step 2)
├── CroppedClusterBuilder (Step 3)
├── CroppedAnalysisVisualizer (Step 4)
├── DetectionMerger (Step 5)
├── IterationManager (Iteration 1)
└── SecondIterationCropper (Iteration 2)
```

## 📋 Prerequisites

- Python 3.7+
- YOLO model file (`.pt` format)
- Input football video file
- Required Python packages (see `requirements.txt`)

## 🚀 Quick Start

### 1. Basic Setup

```bash
# Clone or download the project
cd Yolo_Project_Part_1

# Install dependencies
pip install -r requirements.txt

# Ensure you have:
# - models/best.pt (or your YOLO model)
# - input_video/your_video.mp4
```

### 2. Run Full Pipeline with Iterations

```bash
# Run the complete pipeline with 2 iterations
python run_full_pipeline_with_iterations.py
```

Choose option 1 for the complete automated pipeline.

### 3. Alternative: Step-by-Step Execution

```bash
# For more control, run step-by-step
python run_full_pipeline_with_iterations.py
```

Choose option 2 for step-by-step execution.

## 🔧 Configuration

### Basic Configuration

Edit `pipeline_config.py` to customize:

```python
# Model and input
MODEL_PATH = "models/best.pt"
VIDEO_PATH = "./input_video/08fd33_4.mp4"

# Clustering parameters
CORE_PERCENTILE = 10
FRINGE_PERCENTILE = 90

# Wrong detection lists (customize based on your video)
FIRST_ITERATION_WRONG_LIST = [6, 409, 475, 476, 514, 579, 581, 712, 736, 737, 738, 748, 749]
SECOND_ITERATION_WRONG_LIST = [6, 25, 30, 177, 178, 179, 181, 186, 236, 237, 238, 239, 409, ...]

# Second iteration parameters
SECOND_ITERATION_WINDOW_WIDTH = 480
SECOND_ITERATION_WINDOW_HEIGHT = 270
SECOND_ITERATION_PADDING = 50
```

### Configuration Presets

```python
from pipeline_config import *

# Quick test (faster, less output)
get_quick_test_config()

# Production (full analysis, comprehensive output)
get_production_config()

# Debug (balanced performance and output)
get_debug_config()
```

### Validate Configuration

```bash
python pipeline_config.py
```

## 📊 Pipeline Workflow

### Phase 1: Initial 5-Step Pipeline

1. **Step 1: General Clustering**
   - Load video and run YOLO detection
   - Track objects using ByteTrack
   - Perform three-way clustering (Core/Fringe/Outside)
   - Save cluster results and visualizations

2. **Step 2: Cluster Comparison & Cropping**
   - Merge speed_score and speed_diff clusters
   - Identify target frames for manual review
   - Process wrong detection list
   - Crop video around ball positions

3. **Step 3: Cropped Video Analysis**
   - Run detection on cropped video
   - Apply clustering to cropped detections
   - Save results for comparison

4. **Step 4: Analysis & Visualization**
   - Compare original vs cropped detections
   - Create comparison videos and plots
   - Calculate detection metrics

5. **Step 5: Detection Merging**
   - Merge original and cropped detection results
   - Choose optimal detections for each frame
   - Create final merged detection dataset

### Phase 2: First Iteration Refinement

1. **Build Clusters from Merged Results**
   - Apply clustering to merged detection results
   - Generate new cluster visualizations

2. **Identify Target Frames**
   - Find frames that need manual review
   - Expand target list to include surrounding frames

3. **Save Frames for Manual Review**
   - Export target frames to folder
   - Add frame number annotations

4. **Update Tracks with Wrong List**
   - Remove false positive detections
   - Interpolate ball positions
   - Save updated tracks

5. **Create Final Detection Video**
   - Generate video with refined detections
   - Show interpolation results

### Phase 3: Second Iteration Cropping

1. **Crop with Smaller Windows**
   - Use 480x270 windows (vs. larger first iteration)
   - Center windows on refined ball positions
   - Apply configurable padding

2. **Create Cropping Summary**
   - Generate video showing cropping windows
   - Display ball positions and window boundaries

## 📁 Output Structure

```
output/
├── data/                           # CSV files with detection results
│   ├── {config_name}_speed_score.csv
│   ├── {config_name}_speed_diff.csv
│   ├── {config_name}_iteration_speed_score.csv
│   └── {config_name}_iteration_target_frames.csv
├── tracks/                         # Pickle files with object tracks
│   ├── {config_name}_tracks.pkl
│   ├── {config_name}_modified_tracks.pkl
│   ├── {config_name}_iteration_original_tracks_backup.pkl
│   └── {config_name}_iteration_modified_tracks.pkl
├── videos/                         # Output videos
│   ├── {config_name}_merged_detection.avi
│   ├── {config_name}_iteration_final_detection.avi
│   └── {config_name}_iteration2_cropping_summary.avi
├── frames/                         # Individual frames for review
│   └── {config_name}_iteration_target_frames/
├── cropped/                        # Cropped videos and window data
│   ├── {config_name}_cropped.avi
│   ├── {config_name}_iteration2_cropped.avi
│   ├── {config_name}_cropped_window_xy.csv
│   └── {config_name}_iteration2_cropped_window_xy.csv
├── merged/                         # Merged detection results
│   └── {config_name}_merged_detection_result.csv
└── visualizations/                 # Cluster plots and charts
    └── {config_name}_*.png
```

## 🎮 Usage Examples

### Example 1: Complete Pipeline Run

```python
from pipeline_coordinator import PipelineCoordinator

# Create coordinator
coordinator = PipelineCoordinator("models/best.pt")

# Run complete pipeline with iterations
results = coordinator.run_complete_pipeline(
    video_path="video.mp4",
    config_name="my_analysis",
    cluster_scores=['speed_score', 'speed_diff'],
    core_pct=10,
    fringe_pct=90,
    wrong_list=[6, 409, 475, 476, 514, 579, 581, 712, 736, 737, 738, 748, 749],
    run_detection_merging=True
)

# Run first iteration refinement
iteration_results = coordinator.run_iteration_refinement(
    merged_df_path=f"./output/merged/{results['config_name']}_merged_detection_result.csv",
    original_tracks_path=f"./output/tracks/{results['config_name']}_modified_tracks.pkl",
    video_path="video.mp4",
    wrong_list=[6, 25, 30, 177, 178, 179, 181, 186, 236, 237, 238, 239, 409, ...],
    config_name=f"{results['config_name']}_iteration1"
)

# Run second iteration cropping
cropping_results = coordinator.run_second_iteration_cropping(
    original_video_path="video.mp4",
    updated_tracks_path=iteration_results['tracks_results']['new_tracks_path'],
    config_name=f"{results['config_name']}_iteration1",
    padding=50,
    create_summary=True
)
```

### Example 2: Individual Module Usage

```python
from iteration_manager import IterationManager
from second_iteration_cropper import SecondIterationCropper

# Run iteration refinement
manager = IterationManager("models/best.pt")
iteration_results = manager.run_complete_iteration(
    merged_df_path="merged_detections.csv",
    original_tracks_path="original_tracks.pkl",
    video_path="video.mp4",
    wrong_list=[6, 25, 30, 177, 178, 179, 181, 186, 236, 237, 238, 239, 409, ...],
    config_name="my_config_iteration1"
)

# Run second iteration cropping
cropper = SecondIterationCropper("models/best.pt")
cropping_results = cropper.run_complete_cropping(
    original_video_path="video.mp4",
    updated_tracks_path=iteration_results['tracks_results']['new_tracks_path'],
    config_name="my_config_iteration1",
    padding=50,
    create_summary=True
)
```

### Example 3: Custom Wrong Lists

```python
# Customize wrong detection lists based on your video
first_iteration_wrong = [6, 409, 475, 476, 514, 579, 581, 712, 736, 737, 738, 748, 749]
second_iteration_wrong = [6, 25, 30, 177, 178, 179, 181, 186, 236, 237, 238, 239, 409, ...]

# Use in pipeline
results = coordinator.run_complete_pipeline(
    video_path="video.mp4",
    wrong_list=first_iteration_wrong,
    # ... other parameters
)
```

## 🔍 Manual Review Process

### 1. Review Target Frames

After running the first iteration:

1. Check the `output/frames/{config_name}_iteration_target_frames/` folder
2. Review each frame for false positive detections
3. Note frame numbers with incorrect detections

### 2. Update Wrong List

```python
# Add frame numbers with false positives to your wrong list
wrong_list = [6, 25, 30, 177, 178, 179, 181, 186, 236, 237, 238, 239, 409, ...]

# Use in second iteration
iteration_results = coordinator.run_iteration_refinement(
    # ... other parameters
    wrong_list=wrong_list
)
```

### 3. Iterate as Needed

You can run multiple iterations:

```python
# Third iteration with even smaller windows
third_cropper = ThirdIterationCropper("models/best.pt", window_size=(240, 135))
third_results = third_cropper.run_complete_cropping(...)
```

## 📈 Performance Optimization

### Quick Testing

```python
from pipeline_config import get_quick_test_config

# Apply quick test configuration
get_quick_test_config()

# Run pipeline with faster settings
results = coordinator.run_complete_pipeline(...)
```

### Production Use

```python
from pipeline_config import get_production_config

# Apply production configuration
get_production_config()

# Run pipeline with comprehensive settings
results = coordinator.run_complete_pipeline(...)
```

## 🐛 Troubleshooting

### Common Issues

1. **Model file not found**
   - Ensure `models/best.pt` exists
   - Check file path in `pipeline_config.py`

2. **Video file not found**
   - Ensure input video exists in `input_video/` directory
   - Check file path in `pipeline_config.py`

3. **Memory issues with large videos**
   - Use `get_quick_test_config()` for faster processing
   - Reduce video resolution if possible

4. **Wrong detection lists**
   - Start with provided examples
   - Customize based on your specific video content

### Debug Mode

```python
from pipeline_config import get_debug_config

# Apply debug configuration
get_debug_config()

# Run with balanced settings
results = coordinator.run_complete_pipeline(...)
```

## 🔮 Next Steps

After completing the 2-iteration pipeline:

1. **Run detection on 480x270 cropped video**
   ```python
   from cropped_cluster_builder import CroppedClusterBuilder
   
   cropped_builder = CroppedClusterBuilder("models/best.pt")
   cropped_results = cropped_builder.process_cropped_video(
       cropped_video_path=second_cropping_results['cropping_results']['cropped_video_path'],
       config_name="final_analysis"
   )
   ```

2. **Analyze and compare results**
   ```python
   from cropped_analysis_visualizer import CroppedAnalysisVisualizer
   
   analyzer = CroppedAnalysisVisualizer("models/best.pt")
   analysis_results = analyzer.run_complete_analysis(...)
   ```

3. **Merge final detections**
   ```python
   from detection_merger import DetectionMerger
   
   merger = DetectionMerger("models/best.pt")
   final_results = merger.merge_detection_dataframes(...)
   ```

4. **Continue with additional iterations**
   - Use even smaller windows (240x135)
   - Apply more aggressive filtering
   - Implement custom detection algorithms

## 📚 Additional Resources

- **Module Documentation**: Check individual module docstrings
- **Example Scripts**: See `run_full_pipeline_with_iterations.py`
- **Configuration**: Modify `pipeline_config.py` for customization
- **Output Analysis**: Review generated files in `output/` directory

## 🤝 Contributing

To extend the pipeline:

1. **Add new modules** to the pipeline coordinator
2. **Implement new iteration strategies** in iteration manager
3. **Create custom cropping algorithms** for specific use cases
4. **Add new analysis methods** for detection comparison

## 📄 License

This project is part of the YOLO Project Part 1. Please refer to the project license for usage terms.

---

**🎯 Ready to run your full pipeline with 2 iterations? Start with `python run_full_pipeline_with_iterations.py`!**






