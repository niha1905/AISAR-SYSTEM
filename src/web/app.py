import os
import sys
import cv2
import numpy as np
import tempfile
import time
import json
from flask import Flask, render_template, request, redirect, url_for, jsonify, Response
import threading
from werkzeug.utils import secure_filename

# Add parent directory to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from core import (
    VideoProcessor,
    ObjectDetector,
    LaneDetector,
    TrafficSignDetector,
    RiskAssessor,
    DriverAnalytics,
    Visualizer
)
from models import AISARModel, SHNNModel

# Initialize Flask application with correct template and static paths
app = Flask(__name__, 
            template_folder='templates',
            static_folder='static')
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
analysis_lock = threading.Lock()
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
    # Initialize vehicle_state if not already defined
    vehicle_state = {'position': (0, 0)}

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
        
        # If we have a vehicle detected, use its position
        vehicle = next((obj for obj in objects if obj['class'] in ['car', 'truck', 'bus']), None)
        if vehicle:
            vehicle_state['position'] = vehicle['center']
    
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
        
        # Get AISAR risk with thread safety
        with analysis_lock:
            analysis_results['aisar_risk'] = aisar_model.get_overall_risk()
        
        # Get predictions for SHNN model to use
        collision_risks = aisar_model.get_collision_risks()
        trajectories = aisar_model.get_predicted_trajectories()
        
        predictions = {
            'collision_risks': collision_risks,
            'trajectories': trajectories
        }
        
        # Store AISAR predictions for real-time display with thread safety
        with analysis_lock:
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
        
        # Update risk level with thread safety
        with analysis_lock:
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
        
        # Make driving decision
        shnn_decision = shnn_model.make_decision(vehicle_state, objects, lanes, signs, predictions)
        
        # Update SHNN decision with thread safety
        with analysis_lock:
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
            # Get the aisar_risk value safely
            with analysis_lock:
                aisar_risk = analysis_results['aisar_risk']
                
            driver_analytics.update(shnn_decision, aisar_risk, vehicle_state)
            
            # Update driver analytics with thread safety
            with analysis_lock:
                analysis_results['driver_analytics'] = driver_analytics.get_analytics_summary()
            
            # Add driver analytics overlay
            safety_score = driver_analytics.get_analytics_summary()['safety_scores']['overall_safety']
            safety_text = f"Driver Safety: {safety_score:.1f}/100"
            cv2.putText(processed_frame, safety_text, (10, 60), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # Add recommendations if available
            analytics_summary = driver_analytics.get_analytics_summary()
            recommendations = analytics_summary.get('recommendations', [])
            if recommendations:
                y_pos = 90
                for i, rec in enumerate(recommendations[:2]):  # Show top 2 recommendations
                    rec_text = f"Rec {i+1}: {rec['message']}"
                    cv2.putText(processed_frame, rec_text, (10, y_pos), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
                    y_pos += 30
                
                # Debug info - log recommendations to console
                print(f"Displaying recommendations: {len(recommendations)} found")
                for rec in recommendations:
                    print(f"  - {rec['message']} (Priority: {rec.get('priority', 'unknown')})")
    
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
    total_frames = video_processor.get_total_frames()
    
    # Update analysis results with thread safety
    with analysis_lock:
        analysis_results['total_frames'] = total_frames
        analysis_results['frame_count'] = 0
        # Initialize start time for processing duration calculation
        analysis_results['start_time'] = time.time()
    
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
        
        # Increment frame counter and update FPS with thread safety
        frame_end = time.time()
        frame_time = frame_end - frame_start
        frame_times.append(frame_time)
        if len(frame_times) > 30:  # Calculate average FPS over the last 30 frames
            frame_times.pop(0)
            
        with analysis_lock:
            analysis_results['frame_count'] += 1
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
    # Log the risk values for debugging
    print(f"Sending analysis results - Risk Level: {analysis_results.get('risk_level', 'N/A')}, AISAR Risk: {analysis_results.get('aisar_risk', 'N/A')}")
    return jsonify(analysis_results)

@app.route('/clear')
def clear():
    """Clear the current video and return to upload page"""
    global processed_video_path, video_processor, analysis_results
    
    # Reset video processor
    if video_processor:
        video_processor.release()
        video_processor = None
    
    # Reset processed video path
    processed_video_path = None
    
    # Reset analysis results with thread safety
    with analysis_lock:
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
    
    return redirect(url_for('index'))

@app.route('/generate_report', methods=['POST'])
def generate_report():
    """Generate a comprehensive analysis report"""
    global analysis_results

    try:
        # Ensure analysis is complete
        with analysis_lock:
            if analysis_results['frame_count'] < analysis_results['total_frames']:
                return jsonify({'error': 'Analysis is still in progress. Please wait for it to complete.'}), 400

            # Calculate average metrics
            total_frames = analysis_results['total_frames']
            processed_frames = analysis_results['frame_count']
            
            if processed_frames == 0:
                return jsonify({'error': 'No frames have been processed yet.'}), 400
            
            avg_vehicles = analysis_results['vehicle_count'] / processed_frames
            avg_pedestrians = analysis_results['pedestrian_count'] / processed_frames
            avg_signs = analysis_results['sign_count'] / processed_frames
            avg_risk = analysis_results['risk_level'] / processed_frames
            
            # Get driver analytics data safely
            driver_analytics_data = analysis_results.get('driver_analytics', {})
            if not isinstance(driver_analytics_data, dict):
                driver_analytics_data = {}
                
            safety_scores = driver_analytics_data.get('safety_scores', {})
            if not isinstance(safety_scores, dict):
                safety_scores = {}
                
            recommendations = driver_analytics_data.get('recommendations', [])
            if not isinstance(recommendations, list):
                recommendations = []
            
            # Create report
            report = {
                'summary': {
                    'total_frames': total_frames,
                    'processed_frames': processed_frames,
                    'processing_time': time.time() - analysis_results.get('start_time', time.time())
                },
                'detection_metrics': {
                    'average_vehicles': round(avg_vehicles, 2),
                    'average_pedestrians': round(avg_pedestrians, 2),
                    'average_signs': round(avg_signs, 2)
                },
                'risk_metrics': {
                    'average_risk_level': round(avg_risk, 2),
                    'aisar_risk': analysis_results.get('aisar_risk', 0)
                },
                'driver_analytics': {
                    'safety_score': safety_scores.get('overall_safety', 0),
                    'recommendations': recommendations
                },
                'timestamp': time.strftime('%Y-%m-%d %H:%M:%S')
            }
            
            # Format the report for better readability
            formatted_report = json.dumps(report, indent=4)
            
            # Ensure reports directory exists
            reports_dir = os.path.join(app.static_folder, 'reports')
            os.makedirs(reports_dir, exist_ok=True)
            
            # Save the report to a file
            report_path = os.path.join(reports_dir, 'analysis_report.txt')
            with open(report_path, 'w') as f:
                f.write(formatted_report)
            
            # Return the report URL
            return jsonify({'report_url': url_for('static', filename='reports/analysis_report.txt')})
            
    except Exception as e:
        # Log the error
        app.logger.error(f"Error generating report: {str(e)}")
        return jsonify({'error': f"Failed to generate report: {str(e)}"}), 500

if __name__ == '__main__':
   app.run(debug=True)