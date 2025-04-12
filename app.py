import os
import cv2
import numpy as np
import tempfile
import time
from flask import Flask, render_template, request, redirect, url_for, jsonify, Response
from werkzeug.utils import secure_filename

from video_processor import VideoProcessor
from object_detector import ObjectDetector
from lane_detector import LaneDetector
from traffic_sign_detector import TrafficSignDetector
from risk_assessor import RiskAssessor
from aisar_model import AISARModel
from shnn_model import SHNNModel
from driver_analytics import DriverAnalytics
from visualizer import Visualizer

# Initialize Flask application
app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024  # 50MB max upload size
app.config['ALLOWED_EXTENSIONS'] = {'mp4', 'avi', 'mov', 'mkv'}

# Ensure upload folder exists
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Global settings with defaults
settings = {
    'detect_objects': True,
    'detect_lanes': True,
    'detect_signs': True,
    'assess_risk': True,
    'use_aisar': True,
    'use_shnn': True,
    'use_driver_analytics': True,
    'object_confidence': 0.5,
    'lane_confidence': 0.5,
    'sign_confidence': 0.5,
    'proximity_threshold': 150
}

# Global instances with default parameters
object_detector = ObjectDetector(confidence_threshold=settings['object_confidence'])
lane_detector = LaneDetector(confidence_threshold=settings['lane_confidence'])
sign_detector = TrafficSignDetector(confidence_threshold=settings['sign_confidence'])
risk_assessor = RiskAssessor(proximity_threshold=settings['proximity_threshold'])
aisar_model = AISARModel(history_length=30, prediction_horizon=10)
shnn_model = SHNNModel(learning_rate=0.01, error_threshold=0.2)
driver_analytics = DriverAnalytics(history_length=1000)
visualizer = Visualizer()

# Global variables to store analysis results
analysis_results = {
    'vehicle_count': 0,
    'pedestrian_count': 0,
    'sign_count': 0,
    'risk_level': 0,
    'aisar_risk': 0,
    'shnn_decision': None,
    'driver_analytics': None,
    'fps': 0,
    'frame_count': 0,
    'total_frames': 0
}

# Video processing globals
video_processor = None
processed_video_path = None

def allowed_file(filename):
    """Check if file has an allowed extension"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

def process_frame(frame):
    """Process a single frame with the selected detectors"""
    # Process frame
    processed_frame = frame.copy()
    objects = []
    lanes = []
    signs = []
    risks = []
    
    # Object detection
    if settings['detect_objects']:
        objects = object_detector.detect(processed_frame)
        analysis_results['vehicle_count'] = sum(1 for obj in objects if obj['class'] in ['car', 'truck', 'bus', 'motorcycle'])
        analysis_results['pedestrian_count'] = sum(1 for obj in objects if obj['class'] == 'person')
        
        # Store detailed objects for real-time display
        analysis_results['objects'] = [
            {
                'class': obj['class'],
                'confidence': obj['confidence'],
                'id': obj['id']
            }
            for obj in objects
        ]
    
    # Lane detection
    if settings['detect_lanes']:
        lanes = lane_detector.detect(processed_frame)
        # Store lane info for real-time display
        analysis_results['lanes'] = [
            {
                'position': lane.get('position', 0),
                'confidence': lane.get('confidence', 0)
            }
            for lane in lanes
        ]
    
    # Traffic sign detection
    if settings['detect_signs']:
        signs = sign_detector.detect(processed_frame)
        analysis_results['sign_count'] = len(signs)
        
        # Store sign info for real-time display
        analysis_results['signs'] = [
            {
                'type': sign.get('type', 'unknown'),
                'confidence': sign.get('confidence', 0)
            }
            for sign in signs
        ]
        
        # Visualize signs
        processed_frame = sign_detector.visualize(processed_frame, signs)
    
    # Update AISAR model with all detections
    predictions = {}
    if settings['use_aisar']:
        aisar_model.update(objects, lanes, signs)
        analysis_results['aisar_risk'] = aisar_model.get_overall_risk()
        
        # Get predictions for SHNN model to use
        collision_risks = aisar_model.get_collision_risks()
        trajectories = aisar_model.get_predicted_trajectories()
        
        predictions = {
            'collision_risks': collision_risks,
            'trajectories': trajectories
        }
        
        # Store AISAR predictions for real-time display
        analysis_results['aisar_predictions'] = {
            'collision_risks': [
                {
                    'object_id': risk.get('object_id', 0),
                    'risk_level': risk.get('risk_level', 0)
                }
                for risk in collision_risks
            ],
            'trajectory_count': len(trajectories)
        }
        
        # Visualize AISAR predictions (trajectory lines)
        for obj_id, points in trajectories.items():
            # Only visualize if we have the object in the current frame
            obj = next((o for o in objects if o['id'] == obj_id), None)
            if obj:
                # Draw trajectory line with fading color
                start_point = obj['center']
                for i, point in enumerate(points):
                    # Fade from green to red based on distance
                    alpha = (i + 1) / len(points)
                    color = (0, int(255 * (1 - alpha)), int(255 * alpha))
                    cv2.line(processed_frame, 
                             (int(start_point[0]), int(start_point[1])), 
                             (int(point[0]), int(point[1])), 
                             color, 2)
                    start_point = point
    
    # Risk assessment
    if settings['assess_risk'] and settings['detect_objects']:
        risks = risk_assessor.assess(objects, lanes)
        analysis_results['risk_level'] = risk_assessor.get_overall_risk()
        
        # Store detailed risks for real-time display
        analysis_results['risks'] = [
            {
                'type': risk.get('type', 'unknown'),
                'level': risk.get('level', 'none'),
                'score': risk.get('score', 0)
            }
            for risk in risks
        ]
    
    # SHNN model for driving decisions
    if settings['use_shnn']:
        # Create a basic vehicle state from the first vehicle if available
        vehicle_state = {
            'position': (frame.shape[1] // 2, frame.shape[0] // 2),  # Center of frame
            'speed': 60,  # Default speed
            'heading': 0  # Heading in degrees (0 = north/up)
        }
        
        # If we have a vehicle detected, use its position
        vehicle = next((obj for obj in objects if obj['class'] in ['car', 'truck', 'bus']), None)
        if vehicle:
            vehicle_state['position'] = vehicle['center']
        
        # Make driving decision
        shnn_decision = shnn_model.make_decision(vehicle_state, objects, lanes, signs, predictions)
        analysis_results['shnn_decision'] = {
            'action': shnn_decision['action'],
            'confidence': shnn_decision['confidence'],
            'explanation': shnn_decision['explanation']
        }
        
        # Add decision overlay to frame
        action_text = f"SHNN: {shnn_decision['action'].upper()} ({shnn_decision['confidence']:.2f})"
        cv2.putText(processed_frame, action_text, (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        # Driver analytics
        if settings['use_driver_analytics']:
            driver_analytics.update(shnn_decision, analysis_results['aisar_risk'], vehicle_state)
            analysis_results['driver_analytics'] = driver_analytics.get_analytics_summary()
            
            # Add driver analytics overlay
            safety_score = driver_analytics.get_analytics_summary()['safety_scores']['overall_safety']
            safety_text = f"Driver Safety: {safety_score:.1f}/100"
            cv2.putText(processed_frame, safety_text, (10, 60), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # Add recommendations if available
            recommendations = driver_analytics.get_analytics_summary()['recommendations']
            if recommendations:
                y_pos = 90
                for i, rec in enumerate(recommendations[:2]):  # Show top 2 recommendations
                    rec_text = f"Rec {i+1}: {rec['message']}"
                    cv2.putText(processed_frame, rec_text, (10, y_pos), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
                    y_pos += 30
    
    # Visualization
    if settings['detect_objects']:
        processed_frame = visualizer.draw_objects(processed_frame, objects)
    if settings['detect_lanes']:
        processed_frame = visualizer.draw_lanes(processed_frame, lanes)
    if settings['assess_risk']:
        processed_frame = visualizer.draw_risks(processed_frame, risks)
    
    return processed_frame

def generate_frames(video_path):
    """Generator function for streaming processed video frames"""
    global video_processor, analysis_results
    
    # Initialize or reset video processor
    if video_processor:
        video_processor.release()
    
    video_processor = VideoProcessor(video_path)
    analysis_results['total_frames'] = video_processor.get_total_frames()
    analysis_results['frame_count'] = 0
    
    # Frame timing for FPS calculation
    frame_times = []
    
    while True:
        # Get frame
        success, frame = video_processor.get_next_frame()
        if not success:
            break
        
        # Record frame processing start time
        frame_start = time.time()
        
        # Process the frame
        processed_frame = process_frame(frame)
        
        # Increment frame counter
        analysis_results['frame_count'] += 1
        
        # Calculate FPS
        frame_end = time.time()
        frame_time = frame_end - frame_start
        frame_times.append(frame_time)
        if len(frame_times) > 30:  # Calculate average FPS over the last 30 frames
            frame_times.pop(0)
        analysis_results['fps'] = 1.0 / (sum(frame_times) / len(frame_times)) if frame_times else 0
        
        # Convert to JPEG for streaming
        ret, buffer = cv2.imencode('.jpg', processed_frame)
        frame_bytes = buffer.tobytes()
        
        # Yield the frame in the format expected by Flask's Response
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        
        # Small delay to control frame rate (can be adjusted)
        time.sleep(0.03)

@app.route('/')
def index():
    """Main page"""
    return render_template('index.html', settings=settings)

@app.route('/upload', methods=['POST'])
def upload_file():
    """Handle video file upload"""
    global processed_video_path
    
    # Check if a file was uploaded
    if 'file' not in request.files:
        return redirect(url_for('index'))
    
    file = request.files['file']
    
    # If no file selected
    if file.filename == '':
        return redirect(url_for('index'))
    
    # If valid file
    if file and allowed_file(file.filename):
        # Save the file
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # Store the path for processing
        processed_video_path = filepath
        
        return redirect(url_for('analyze'))
    
    return redirect(url_for('index'))

@app.route('/analyze')
def analyze():
    """Video analysis page"""
    if not processed_video_path:
        return redirect(url_for('index'))
    
    return render_template('analyze.html', settings=settings)

@app.route('/video_feed')
def video_feed():
    """Video streaming route"""
    if not processed_video_path:
        return "No video to process", 400
    
    return Response(generate_frames(processed_video_path),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/update_settings', methods=['POST'])
def update_settings():
    """Update processing settings via AJAX"""
    global settings, object_detector, lane_detector, sign_detector, risk_assessor
    
    # Update settings from form
    settings['detect_objects'] = 'detect_objects' in request.form
    settings['detect_lanes'] = 'detect_lanes' in request.form
    settings['detect_signs'] = 'detect_signs' in request.form
    settings['assess_risk'] = 'assess_risk' in request.form
    settings['use_aisar'] = 'use_aisar' in request.form
    settings['use_shnn'] = 'use_shnn' in request.form
    settings['use_driver_analytics'] = 'use_driver_analytics' in request.form
    
    # Update numeric settings with validation
    try:
        object_confidence = float(request.form.get('object_confidence', 0.5))
        settings['object_confidence'] = max(0.1, min(1.0, object_confidence))
        
        lane_confidence = float(request.form.get('lane_confidence', 0.5))
        settings['lane_confidence'] = max(0.1, min(1.0, lane_confidence))
        
        sign_confidence = float(request.form.get('sign_confidence', 0.5))
        settings['sign_confidence'] = max(0.1, min(1.0, sign_confidence))
        
        proximity_threshold = int(request.form.get('proximity_threshold', 150))
        settings['proximity_threshold'] = max(50, min(300, proximity_threshold))
    except (ValueError, TypeError):
        pass  # Use defaults if conversion fails
    
    # Update detector instances with new parameters
    object_detector = ObjectDetector(confidence_threshold=settings['object_confidence'])
    lane_detector = LaneDetector(confidence_threshold=settings['lane_confidence'])
    sign_detector = TrafficSignDetector(confidence_threshold=settings['sign_confidence'])
    risk_assessor = RiskAssessor(proximity_threshold=settings['proximity_threshold'])
    
    return jsonify({'success': True, 'settings': settings})

@app.route('/get_analysis_results')
def get_analysis_results():
    """Return current analysis results as JSON for AJAX updates"""
    return jsonify(analysis_results)

@app.route('/clear')
def clear():
    """Clear the current video and return to upload page"""
    global processed_video_path, video_processor
    
    if video_processor:
        video_processor.release()
        video_processor = None
    
    processed_video_path = None
    
    return redirect(url_for('index'))

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False)