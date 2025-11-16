import numpy as np
import cv2
import os
import argparse
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score, roc_auc_score

# Import models
from object_detector import ObjectDetector
from lane_detector import LaneDetector
from traffic_sign_detector import TrafficSignDetector
from risk_assessor import RiskAssessor
from shnn_model import SHNNModel

# Import evaluation functions
from temp_evaluation import (
    compute_iou, 
    evaluate_object_detection, 
    evaluate_lane_detection, 
    evaluate_sign_classification, 
    evaluate_risk_assessment, 
    evaluate_decision_making
)

def load_test_image(path):
    """Load a test image for evaluation"""
    if os.path.exists(path):
        return cv2.imread(path)
    else:
        print(f"Warning: Test image {path} not found. Using blank image.")
        return np.zeros((720, 1280, 3), dtype=np.uint8)

def extract_frames_from_video(video_path, max_frames=10):
    """Extract frames from a video file for evaluation"""
    if not os.path.exists(video_path):
        print(f"Error: Video file {video_path} not found.")
        return []
    
    print(f"Extracting frames from video: {video_path}")
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print("Error: Could not open video file.")
        return []
    
    frames = []
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_interval = max(1, total_frames // max_frames)
    
    print(f"Total frames: {total_frames}, extracting {min(max_frames, total_frames)} frames")
    
    frame_count = 0
    while cap.isOpened() and len(frames) < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        
        if frame_count % frame_interval == 0:
            frames.append(frame)
            print(f"Extracted frame {frame_count}/{total_frames}")
        
        frame_count += 1
    
    cap.release()
    print(f"Extracted {len(frames)} frames from video")
    return frames

def prepare_test_data(video_path=None):
    """Prepare test data for evaluation"""
    test_frames = []
    
    # If video path is provided, extract frames from video
    if video_path and os.path.exists(video_path):
        test_frames = extract_frames_from_video(video_path)
    
    # If no video or frames extracted, check for test images in temp_frames directory
    if not test_frames:
        test_frames_dir = "r:/Projects/drive123/VideoAnalytics/temp_frames"
        
        if os.path.exists(test_frames_dir):
            frame_files = [f for f in os.listdir(test_frames_dir) if f.endswith(('.jpg', '.png'))]
            if frame_files:
                test_frames = [load_test_image(os.path.join(test_frames_dir, f)) for f in sorted(frame_files)[:10]]
    
    # If still no frames, create synthetic test data
    if not test_frames:
        print("No video or test frames found. Creating synthetic test data.")
        # Create a synthetic road scene
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        # Draw road (gray)
        cv2.rectangle(frame, (0, 360), (1280, 720), (120, 120, 120), -1)
        # Draw lane markings (white)
        cv2.line(frame, (320, 720), (500, 360), (255, 255, 255), 5)
        cv2.line(frame, (960, 720), (780, 360), (255, 255, 255), 5)
        # Draw a car (blue)
        cv2.rectangle(frame, (600, 500), (680, 550), (255, 0, 0), -1)
        # Draw a traffic sign (red circle)
        cv2.circle(frame, (900, 300), 30, (0, 0, 255), -1)
        
        test_frames = [frame]
    
    # Create ground truth data (for synthetic data or as placeholders for real data)
    # For real video, these are just placeholders and will be compared against model predictions
    gt_data = {
        'object_detection': {
            'boxes': [[600, 500, 80, 50]],  # [x, y, w, h]
            'classes': ['car']
        },
        'lane_detection': {
            'lanes': [320, 960]  # x-coordinates of lane centers
        },
        'sign_classification': {
            'signs': [0],  # Class IDs
            'locations': [[900, 300, 60, 60]]  # [x, y, w, h]
        },
        'risk_assessment': {
            'risks': [0.3]  # Risk scores (0-1)
        },
        'decision_making': {
            'actions': [0]  # Action IDs
        }
    }
    
    return test_frames, gt_data

def evaluate_models(video_path=None, save_output=False):
    """Evaluate all models and print results"""
    print("\n========== Starting Model Evaluation ==========")
    
    # Initialize models
    print("\nInitializing models...")
    object_detector = ObjectDetector(confidence_threshold=0.5)
    lane_detector = LaneDetector(confidence_threshold=0.5)
    sign_detector = TrafficSignDetector(confidence_threshold=0.5)
    risk_assessor = RiskAssessor(proximity_threshold=150)
    shnn_model = SHNNModel()
    
    # Load test data
    test_frames, gt_data = prepare_test_data(video_path)
    print(f"Loaded {len(test_frames)} test frames")
    
    # Setup output video if saving is enabled
    output_video = None
    if save_output and test_frames:
        output_path = "r:/Projects/drive123/VideoAnalytics/evaluation_output.mp4"
        height, width = test_frames[0].shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        output_video = cv2.VideoWriter(output_path, fourcc, 10.0, (width, height))
        print(f"Saving output video to: {output_path}")
    
    # Evaluate Object Detection
    print("\n========== Object Detection Evaluation ==========")
    all_gt_boxes = []
    all_pred_boxes = []
    
    for i, frame in enumerate(test_frames):
        # Get ground truth boxes
        gt_boxes = gt_data['object_detection']['boxes']
        all_gt_boxes.extend(gt_boxes)
        
        # Get predictions
        detections = object_detector.detect(frame)
        pred_boxes = [det['bbox'] for det in detections]
        all_pred_boxes.extend(pred_boxes)
        
        print(f"Frame {i+1}/{len(test_frames)} detected {len(detections)} objects")
        
        # Visualize detections if saving output
        if save_output and output_video is not None:
            vis_frame = frame.copy()
            for det in detections:
                x, y, w, h = det['bbox']
                cv2.rectangle(vis_frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(vis_frame, f"{det['class']}", (x, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            
            # Add frame number and model name
            cv2.putText(vis_frame, f"Frame {i+1} - Object Detection", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            output_video.write(vis_frame)
    
    # Evaluate object detection performance
    if all_gt_boxes and all_pred_boxes:
        precision, recall, f1 = evaluate_object_detection(all_gt_boxes, all_pred_boxes)
        print(f"Precision         : {precision*100:.2f}%")
        print(f"Recall            : {recall*100:.2f}%")
        print(f"F1-Score          : {f1*100:.2f}%")
    else:
        print("No objects detected or no ground truth available")
    
    # Evaluate Lane Detection
    print("\n========== Lane Detection Evaluation ==========")
    all_gt_lanes = []
    all_pred_lanes = []
    
    for frame in test_frames:
        # Get ground truth lanes
        gt_lanes = gt_data['lane_detection']['lanes']
        all_gt_lanes.extend(gt_lanes)
        
        # Get predictions
        lane_detections = lane_detector.detect(frame)
        # Extract lane centers (if available)
        pred_lanes = []
        for lane in lane_detections:
            if lane['type'] == 'center':
                pred_lanes.append(lane['position'])
            elif 'points' in lane and lane['points']:
                # Use the x-coordinate of the first point as an approximation
                pred_lanes.append(lane['points'][0][0])
        
        all_pred_lanes.extend(pred_lanes)
        print(f"Frame detected {len(lane_detections)} lanes")
    
    # Evaluate lane detection performance
    if all_gt_lanes and all_pred_lanes:
        precision, recall, f1, mean_error = evaluate_lane_detection(all_gt_lanes, all_pred_lanes)
        print(f"Precision         : {precision*100:.2f}%")
        print(f"Recall            : {recall*100:.2f}%")
        print(f"F1-Score          : {f1*100:.2f}%")
        print(f"Mean Lane Error   : {mean_error:.2f} pixels")
    else:
        print("No lanes detected or no ground truth available")
    
    # Evaluate Traffic Sign Recognition
    print("\n========== Traffic Sign Recognition Evaluation ==========")
    all_gt_signs = []
    all_pred_signs = []
    
    for frame in test_frames:
        # Get ground truth signs
        gt_signs = gt_data['sign_classification']['signs']
        all_gt_signs.extend(gt_signs)
        
        # Get predictions
        sign_detections = sign_detector.detect(frame)
        # Convert sign types to numeric IDs for evaluation
        sign_type_to_id = {'stop': 0, 'yield': 1, 'speed_limit': 2, 'crosswalk': 3, 'unknown': 4}
        pred_signs = [sign_type_to_id.get(det['type'], 4) for det in sign_detections]
        all_pred_signs.extend(pred_signs)
        
        print(f"Frame detected {len(sign_detections)} signs")
    
    # Evaluate sign classification performance
    if all_gt_signs and all_pred_signs:
        # Make sure lists are the same length for evaluation
        min_len = min(len(all_gt_signs), len(all_pred_signs))
        try:
            precision, recall, f1, accuracy = evaluate_sign_classification(
                all_gt_signs[:min_len], all_pred_signs[:min_len]
            )
            print(f"Precision         : {precision*100:.2f}%")
            print(f"Recall            : {recall*100:.2f}%")
            print(f"F1-Score          : {f1*100:.2f}%")
            print(f"Accuracy          : {accuracy*100:.2f}%")
        except Exception as e:
            print(f"Error in sign classification evaluation: {e}")
            # Calculate simple accuracy
            matches = sum(1 for i in range(min_len) if all_gt_signs[i] == all_pred_signs[i])
            accuracy = matches / min_len if min_len > 0 else 0
            print(f"Simple Accuracy   : {accuracy*100:.2f}%")
    else:
        print("No signs detected or no ground truth available")
    
    # Evaluate Risk Assessment
    print("\n========== Risk Assessment Evaluation ==========")
    all_gt_risks = []
    all_pred_risks = []
    
    for i, frame in enumerate(test_frames):
        # Process frame with all detectors to get inputs for risk assessment
        objects = object_detector.detect(frame)
        lanes = lane_detector.detect(frame)
        
        # Get ground truth risks (binary for this evaluation)
        gt_risks = gt_data['risk_assessment']['risks']
        all_gt_risks.extend(gt_risks)
        
        # Get risk predictions
        risks = risk_assessor.assess(objects, lanes)
        # Normalize overall risk to 0-1 range for evaluation
        overall_risk = risk_assessor.get_overall_risk() / 10.0
        all_pred_risks.append(overall_risk)
        
        print(f"Frame risk assessment: {overall_risk:.2f}")
    
    # Evaluate risk assessment performance
    if all_gt_risks and all_pred_risks:
        # Make sure lists are the same length for evaluation
        min_len = min(len(all_gt_risks), len(all_pred_risks))
        if min_len > 1:  # Need at least 2 samples for ROC-AUC
            try:
                # Convert ground truth risks to binary (0 or 1) if they're not already
                binary_gt_risks = [1 if risk >= 0.5 else 0 for risk in all_gt_risks[:min_len]]
                auc = evaluate_risk_assessment(binary_gt_risks, all_pred_risks[:min_len])
                print(f"ROC-AUC Score     : {auc:.2f}")
            except Exception as e:
                print(f"Error calculating ROC-AUC: {e}")
                print(f"Average Risk Score: {sum(all_pred_risks)/len(all_pred_risks):.2f}")
        else:
            print("Not enough samples for ROC-AUC evaluation")
    else:
        print("No risk assessments or no ground truth available")
    
    # Evaluate Decision Making
    print("\n========== Decision-Making (SHNN) Evaluation ==========")
    all_gt_actions = []
    all_pred_actions = []
    
    for i, frame in enumerate(test_frames):
        # Process frame with all detectors to get inputs for decision making
        objects = object_detector.detect(frame)
        lanes = lane_detector.detect(frame)
        signs = sign_detector.detect(frame)
        
        # Create a simple current state and predictions
        current_state = {
            'velocity': [30.0, 0.0],  # [vx, vy] in km/h
            'objects': objects,
            'lanes': lanes
        }
        
        predictions = {
            'future_positions': [],
            'collision_risks': []
        }
        
        # Get ground truth actions
        gt_actions = gt_data['decision_making']['actions']
        all_gt_actions.extend(gt_actions)
        
        # Get decision predictions
        decision = shnn_model.make_decision(current_state, objects, lanes, signs, predictions)
        # Convert action string to numeric ID for evaluation
        action_to_id = {
            'maintain_speed': 0, 
            'decelerate': 1, 
            'accelerate': 2, 
            'change_lane_left': 3, 
            'change_lane_right': 4
        }
        pred_action = action_to_id.get(decision['action'], 0)
        all_pred_actions.append(pred_action)
        
        print(f"Frame decision: {decision['action']} (confidence: {decision['confidence']:.2f})")
    
    # Evaluate decision making performance
    if all_gt_actions and all_pred_actions:
        # Make sure lists are the same length for evaluation
        min_len = min(len(all_gt_actions), len(all_pred_actions))
        accuracy = evaluate_decision_making(all_gt_actions[:min_len], all_pred_actions[:min_len])
        print(f"Decision Accuracy : {accuracy*100:.2f}%")
    else:
        print("No decisions or no ground truth available")
    
    # Close output video if it was created
    if output_video is not None:
        output_video.release()
        print(f"Output video saved successfully")
    
    print("\n✅ Model Evaluation Complete")

if __name__ == "__main__":
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Evaluate video analytics models')
    parser.add_argument('--video', type=str, help='Path to input video file')
    parser.add_argument('--save', action='store_true', help='Save output video with visualizations')
    args = parser.parse_args()
    
    # Run evaluation with provided arguments
    evaluate_models(video_path=args.video, save_output=args.save)