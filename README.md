# Football Video Analysis Pipeline

A comprehensive computer vision pipeline for analyzing football videos using YOLO object detection models with advanced merging, clustering, and metrics analysis capabilities.

## 🚀 Features

### Core Capabilities
- **Multi-Model YOLO Detection**: Support for YOLOv5, YOLOv8, and YOLOv10 models
- **Enhanced Detection Merging**: TP-priority logic with spatial false positive filtering
- **Three-Way Clustering**: Core, Fringe, and Outside detection classification
- **Comprehensive Metrics**: Precision, Recall, F1, MOTA, MOTP, and confidence analysis
- **Video Processing**: Frame extraction, annotation, and video generation
- **Iterative Analysis**: Multi-phase pipeline with post-merging workflows

### Advanced Features
- **Coordinate Transformation**: Automatic cropped window offset handling
- **Confidence Analysis**: Calibration analysis and optimal threshold finding
- **Visualization**: Bar charts, scatter plots, precision-recall curves
- **Target Frame Generation**: Automated false positive identification for manual review
- **Model Comparison**: Side-by-side performance analysis across different models

## 📁 Project Structure

```
├── enhanced_detection_merger.py    # Core enhanced merging logic
├── trackers/
│   └── tracker.py                  # Object tracking and clustering
├── metrics/
│   └── metrics.py                  # Comprehensive metrics calculation
├── utils/
│   ├── cluster_utils.py           # Clustering utilities
│   ├── video_utils.py             # Video processing utilities
│   └── bbox_utils.py              # Bounding box operations
├── run_enhanced_merging.py        # Enhanced merging pipeline
├── run_metrics_analysis_simple.py # Comprehensive metrics analysis
├── run_iter1_post_merging.py      # Post-merging clustering workflow
├── run_phase1_steps_1_only.py     # Phase 1 clustering analysis
├── main.py                        # Main entry point
└── pipeline_config.py             # Configuration management
```

## 🛠️ Installation

### Prerequisites
- Python 3.8+
- OpenCV
- Pandas
- NumPy
- Matplotlib
- Ultralytics (for YOLO models)

### Setup
```bash
# Clone the repository
git clone <repository-url>
cd football-video-analysis

# Install dependencies
pip install ultralytics opencv-python pandas numpy matplotlib

# Place your trained YOLO models in trained_models/
# Place your input video in input_video/
```

## 🎯 Quick Start

### 1. Run Enhanced Merging Pipeline
```bash
python run_enhanced_merging.py
```

### 2. Generate Comprehensive Metrics
```bash
python run_metrics_analysis_simple.py
```

### 3. Run Post-Merging Clustering
```bash
python run_iter1_post_merging.py
```

### 4. Use Main Entry Point
```bash
python main.py enhanced    # Run enhanced merging
python main.py metrics     # Run metrics analysis
python main.py iter1       # Run post-merging clustering
python main.py phase1      # Run phase 1 clustering
```

## 📊 Pipeline Workflow

### Phase 1: Initial Analysis
1. **Original Detection**: Run YOLO inference on full video
2. **Cropped Detection**: Run YOLO inference on cropped regions
3. **Clustering**: Three-way clustering (Core/Fringe/Outside)
4. **Target Frame Generation**: Identify frames for manual FP filtering

### Enhanced Merging
1. **TP-Priority Logic**: Prioritize true positive detections
2. **Spatial FP Filtering**: Remove spatially inconsistent detections
3. **Coordinate Adjustment**: Apply cropped window offsets
4. **Speed Calculation**: Compute movement-based metrics

### Post-Merging Analysis
1. **Cluster Building**: Build clusters on Fringe frames only
2. **Target Frame Generation**: Create frames for manual review
3. **Visualization**: Generate annotated target frames

### Metrics Analysis
1. **Basic Metrics**: Precision, Recall, F1, MOTA, MOTP
2. **Confidence Analysis**: Calibration and threshold optimization
3. **Model Comparison**: Side-by-side performance evaluation
4. **Visualization**: Charts and plots for analysis

## 📈 Performance Results

### Model Performance Comparison (F1 Scores)

| Model | Original | Cropped | Enhanced | Improvement |
|-------|----------|---------|----------|-------------|
| YOLOv5_50 | 0.529 | 0.505 | **0.709** | +34% |
| YOLOv5_100 | 0.477 | 0.503 | **0.669** | +40% |
| YOLOv8_50 | 0.497 | 0.434 | **0.658** | +32% |
| YOLOv8_100 | 0.493 | 0.503 | **0.687** | +39% |
| YOLOv10_50 | 0.432 | 0.547 | **0.703** | +63% |
| YOLOv10_100 | 0.477 | 0.522 | **0.695** | +46% |

### Key Insights
- **Enhanced merging consistently outperforms** original and cropped detections
- **YOLOv10_50 shows the highest improvement** (+63% F1 score)
- **Best overall performance**: YOLOv10_100 enhanced (F1=0.695)
- **Cropped detections** provide good precision but limited recall

## 🔧 Configuration

### Model Configuration
Edit `pipeline_config.py` to configure:
- Model paths and descriptions
- Clustering parameters (core_pct, fringe_pct)
- Analysis thresholds
- Output directory structure

### Enhanced Merging Configuration
Use `enhanced_merging_config.yaml` for:
- Model-specific settings
- File paths and naming conventions
- Analysis parameters

## 📁 Output Structure

```
output/
├── data/                          # Raw detection results
├── enhanced/                      # Enhanced merging results
│   ├── yolov5_50/
│   │   ├── yolov5_50_iter1_merged_result_df.csv
│   │   └── yolov5_50_iter1_result.avi
│   └── ...
├── metrics_analysis/              # Metrics and visualizations
│   ├── model_comparison_dashboard.png
│   ├── confidence_analysis_plots.png
│   └── metrics_comprehensive_summary_*.csv
├── frames/                        # Extracted target frames
└── videos/                        # Generated analysis videos
```

## 🎨 Visualizations

The pipeline generates comprehensive visualizations:

- **Model Comparison Dashboard**: Bar charts comparing performance across models
- **Confidence Analysis**: Scatter plots of confidence vs accuracy
- **Precision-Recall Curves**: Performance curves for each model
- **Distribution Plots**: Confidence score distributions
- **Target Frame Annotations**: Manually reviewable frames with detections

## 🔬 Technical Details

### Enhanced Merging Algorithm
1. **TP-Priority Selection**: Prioritize detections with higher confidence or better speed consistency
2. **Spatial FP Filtering**: Remove detections that are spatially inconsistent with previous frames
3. **Coordinate Transformation**: Apply proper offsets for cropped detections
4. **Speed Calculation**: Compute movement-based metrics for clustering

### Clustering Methodology
- **Core**: High-confidence, consistent detections (bottom 10% speed scores)
- **Fringe**: Medium-confidence detections (10-90% speed scores)
- **Outside**: Low-confidence, inconsistent detections (top 10% speed scores)

### Metrics Calculation
- **IoU-based Matching**: 0.5 threshold for true positive classification
- **MOTA**: Multiple Object Tracking Accuracy
- **MOTP**: Multiple Object Tracking Precision
- **Confidence Calibration**: Analysis of confidence vs actual accuracy

## 🚀 Advanced Usage

### Custom Model Integration
```python
from enhanced_detection_merger import EnhancedDetectionMerger

# Initialize with your model
merger = EnhancedDetectionMerger("path/to/your/model.pt", "custom_setup")

# Run enhanced merging
results = merger.run_complete_enhanced_merging(
    original_df_path="path/to/original.csv",
    cropped_df_path="path/to/cropped.csv",
    cropped_window_csv_path="path/to/window.csv",
    original_video_path="path/to/video.mp4"
)
```

### Custom Metrics Analysis
```python
from metrics import compute_metrics, confidence_analysis

# Calculate basic metrics
metrics = compute_metrics(ground_truth_df, detection_df)

# Perform confidence analysis
conf_analysis = confidence_analysis(ground_truth_df, detection_df)
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- [Ultralytics](https://github.com/ultralytics/ultralytics) for YOLO model implementations
- OpenCV community for computer vision tools
- Pandas and NumPy teams for data processing capabilities

## 📞 Support

For questions, issues, or contributions, please:
- Open an issue on GitHub
- Check the documentation in the code
- Review the configuration files for setup guidance

---

**Note**: This pipeline is designed for football video analysis but can be adapted for other sports or object detection tasks with appropriate modifications to the configuration and model training.
