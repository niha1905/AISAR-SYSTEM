# AISAR(ARTIFICIAL INTELLIGENCE BASED SITUATIONAL AWARENESS AND ROAD SAFETY SYSTEM) - Intelligent Video Analysis System FOR ROAD SAFETY

An advanced real-time video analysis system that combines computer vision, AI risk assessment, and driver safety analytics for comprehensive traffic scene understanding and autonomous driving decision-making.

## 🎯 Project Overview

AISAR is a full-stack application that processes video streams to detect objects, lanes, traffic signs, and assess safety risks. It integrates multiple AI models (AISAR, SHNN) to provide real-time recommendations and safety analytics for driver behavior analysis.

## 🛠️ Tech Stack

### Backend
- **Flask** (Python) - Web framework for Python backend
- **Express.js** (Node.js) - Alternative web server with Socket.IO support
- **OpenCV** (cv2) - Computer vision library for video processing and frame manipulation
- **NumPy** - Numerical computing and array operations
- **YOLOv8** - Object detection model (yolov8n.pt)

### Frontend
- **HTML/CSS/JavaScript** - Web UI
- **Socket.IO** - Real-time bidirectional communication
- **Bootstrap** - Responsive UI components (optional)

### AI/ML Components
- **AISAR Model** - AI Situational Awareness and Response for collision prediction
- **SHNN Model** - Situational Hybrid Neural Network for decision-making
- **Driver Analytics** - Safety scoring and behavior analysis

### Python Dependencies
```
flask>=3.1.0
numpy>=2.2.4
opencv-python>=4.11.0.86
streamlit>=1.44.1
```

### Node.js Dependencies
```
express: ^5.1.0
multer: ^1.4.5-lts.2
socket.io: ^4.8.1
```

## 📁 Project Structure

```
VideoAnalytics/
├── app.py                          # Flask main application
├── server.js                       # Express.js server with Socket.IO
├── pyproject.toml                  # Python project configuration
├── package.json                    # Node.js dependencies
│
├── Python Modules/
│   ├── video_processor.py          # Video frame extraction and processing
│   ├── object_detector.py          # Object detection using YOLOv8
│   ├── lane_detector.py            # Lane detection
│   ├── traffic_sign_detector.py    # Traffic sign classification
│   ├── risk_assessor.py            # Risk assessment logic
│   ├── aisar_model.py              # AISAR collision prediction model
│   ├── shnn_model.py               # SHNN decision-making model
│   ├── driver_analytics.py         # Driver behavior and safety analytics
│   ├── visualizer.py               # Frame visualization/annotation
│   ├── generate_metrics.py         # Metrics generation utilities
│   ├── model_evaluation.py         # Model performance evaluation
│   └── utils.py                    # Utility functions
│
├── JavaScript Modules/
│   ├── js/video_processor.js       # Video processing in Node.js
│   ├── js/object_detector.js       # Object detection wrapper
│   ├── js/lane_detector.js         # Lane detection wrapper
│   ├── js/risk_assessor.js         # Risk assessment wrapper
│   └── js/visualizer.js            # Frame visualization
│
├── Web Interface/
│   ├── templates/
│   │   ├── index.html              # Upload page (Flask)
│   │   ├── analyze.html            # Analysis/streaming page (Flask)
│   │   └── base.html               # Base template
│   ├── public/
│   │   ├── index.html              # Main page (Express)
│   │   ├── css/styles.css          # Stylesheets
│   │   └── js/app.js               # Frontend JavaScript
│   └── static/
│       ├── css/style.css           # Additional styles
│       ├── js/main.js              # Frontend logic
│       ├── uploads/                # User uploaded videos
│       └── reports/                # Generated analysis reports
│
├── Models/
│   ├── yolov8n.pt                  # YOLOv8 nano model weights
│   └── README.md                   # Model documentation
│
└── .gitignore                      # Git ignore configuration
```

## 🚀 Getting Started

### Prerequisites
- Python 3.11+
- Node.js 16+
- FFmpeg (for video processing)

### Installation

#### Python Setup
```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On Linux/Mac:
source venv/bin/activate

# Install dependencies
pip install -r pyproject.toml
# or
pip install flask numpy opencv-python streamlit
```

#### Node.js Setup
```bash
# Install dependencies
npm install
```

### Running the Application

#### Flask Backend
```bash
python app.py
```
Access the web interface at `http://localhost:5000`

#### Express.js Server
```bash
node server.js
```
Access the web interface at `http://localhost:5000`

## 📊 Features

### Video Processing
- Real-time frame extraction and processing
- Support for MP4, AVI, MOV, MKV formats
- Configurable frame processing rate
- FPS monitoring and reporting

### Object Detection
- Vehicle detection (cars, trucks, buses, motorcycles)
- Pedestrian detection
- Multi-object tracking
- Adjustable confidence thresholds

### Lane Detection
- Lane line identification
- Lane position estimation
- Lane confidence scoring

### Traffic Sign Detection
- Sign classification
- Sign localization
- Confidence-based filtering

### Risk Assessment
- Proximity-based collision risk
- Multi-factor risk evaluation
- Real-time risk scoring
- Risk visualization on video frames

### AI Models
- **AISAR Model**: Collision risk prediction with trajectory forecasting
- **SHNN Model**: Decision-making for driving actions
- **Driver Analytics**: Safety score calculation and recommendations

### Analysis & Reports
- Real-time streaming video analysis
- Comprehensive analysis reports
- JSON export of metrics
- Historical data tracking

## 🔧 Configuration

### Object Confidence Threshold (0.0-1.0)
Controls sensitivity of object detection. Lower values detect more objects.

### Lane Confidence Threshold (0.0-1.0)
Controls lane detection sensitivity.

### Sign Confidence Threshold (0.0-1.0)
Controls traffic sign detection sensitivity.

### Proximity Threshold (50-300 pixels)
Distance threshold for collision risk assessment.

## 📈 Analysis Output

### Real-time Metrics
- Vehicle count
- Pedestrian count
- Traffic signs detected
- Risk level
- AISAR risk prediction
- SHNN decision and confidence
- Driver safety score
- Processing FPS

### Generated Reports
```json
{
  "summary": {
    "total_frames": 1000,
    "processed_frames": 1000,
    "processing_time": 45.2
  },
  "detection_metrics": {
    "average_vehicles": 3.5,
    "average_pedestrians": 1.2,
    "average_signs": 0.8
  },
  "risk_metrics": {
    "average_risk_level": 0.35,
    "aisar_risk": 0.42
  },
  "driver_analytics": {
    "safety_score": 85.3,
    "recommendations": [...]
  }
}
```

## 🤖 AI Models

### AISAR (AI Situational Awareness and Response)
- Maintains temporal history of detections
- Predicts object trajectories
- Calculates collision probabilities
- Outputs overall scene risk assessment

### SHNN (Situational Hybrid Neural Network)
- Combines multiple input signals
- Makes driving decisions (accelerate, brake, turn)
- Provides confidence scores
- Generates action explanations

### Driver Analytics
- Tracks driver behavior over time
- Calculates safety scores
- Generates personalized recommendations
- Identifies risky driving patterns

## 📝 API Endpoints (Flask)

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Main upload page |
| POST | `/upload` | Upload video file |
| GET | `/analyze` | Analysis page |
| GET | `/video_feed` | Stream processed video |
| POST | `/update_settings` | Update analysis settings |
| GET | `/get_analysis_results` | Get current metrics (JSON) |
| POST | `/generate_report` | Generate analysis report |
| GET | `/clear` | Reset and return to upload |

## 🔌 WebSocket Events (Express)

| Event | Direction | Description |
|-------|-----------|-------------|
| `connection` | Server | Client connected |
| `start-processing` | Client→Server | Start video processing |
| `frame` | Server→Client | Send processed frame |
| `video-info` | Server→Client | Send video metadata |
| `processing-complete` | Server→Client | Processing finished |
| `error` | Server→Client | Error message |

## 📊 File Sizes & Performance

- **YOLOv8 Model**: ~35MB
- **Max Upload Size**: 50MB
- **Typical Processing**: ~30 FPS (depends on CPU)
- **Memory Usage**: ~500MB-1GB during processing

## 🔄 Workflow

1. **User uploads video** → Flask/Express receives file
2. **Frame extraction** → VideoProcessor reads frames
3. **Object detection** → YOLO detects vehicles, pedestrians
4. **Lane detection** → Identifies road lanes
5. **Sign detection** → Classifies traffic signs
6. **AISAR processing** → Predicts trajectories and risks
7. **Risk assessment** → Evaluates collision probability
8. **SHNN decision** → Generates driving action
9. **Driver analytics** → Updates safety metrics
10. **Visualization** → Annotates frame with results
11. **Streaming** → Sends frame to frontend
12. **Report generation** → Creates analysis summary

## 🐛 Troubleshooting

### Video Processing Slow
- Reduce processing rate in settings
- Lower object detection confidence
- Process every Nth frame instead of every frame

### Out of Memory
- Process smaller video files
- Reduce model input resolution
- Increase garbage collection

### Model Not Loading
- Ensure `yolov8n.pt` is in project root
- Check Python OpenCV installation
- Verify CUDA availability (if using GPU)

## 📚 Dependencies Management

Update dependencies using:
```bash
# Python
pip install --upgrade -r requirements.txt

# Node.js
npm update
```

## 📝 License

[Add your license information here]

## 👥 Contributors

[Add contributor information here]

## 📧 Support

For issues and questions, please create an issue in the project repository.
