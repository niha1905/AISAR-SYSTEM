import cv2
import numpy as np
from ultralytics import YOLO
from collections import deque
import torch

class ObjectDetector:
    """
    Handles object detection in video frames using YOLOv8.
    """

    def __init__(self, confidence_threshold=0.5, iou_threshold=0.45, max_track_length=30):
        """
        Initialize object detector with YOLOv8 model and tracking parameters.

        Args:
            confidence_threshold (float): Minimum confidence score for detections
            iou_threshold (float): IoU threshold for non-maximum suppression
            max_track_length (int): Maximum number of frames to track an object
        """
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        self.max_track_length = max_track_length
        
        # Initialize YOLOv8 model
        print("Loading YOLOv8 model...")
        self.model = YOLO('yolov8n.pt')  # Using nano version for speed, can use 'yolov8s.pt' or 'yolov8m.pt' for better accuracy
        
        # Define target classes for road and vehicle-related objects
        self.target_classes = {
            0: 'person', 1: 'bicycle', 2: 'car', 3: 'motorcycle', 5: 'bus', 7: 'truck',
            9: 'traffic light', 11: 'stop sign', 13: 'parking meter', 14: 'bench',
            15: 'bird', 16: 'cat', 17: 'dog', 18: 'horse', 19: 'sheep', 20: 'cow'
        }
        
        # For tracking objects between frames
        self.tracks = {}  # Dictionary to store track information
        self.track_counter = 0
        self.track_history = {}  # Store history of each track
        self.frame_count = 0

    def detect(self, frame):
        """
        Detect objects in a single frame using YOLOv8.

        Args:
            frame (numpy.ndarray): The frame to analyze

        Returns:
            list: List of dictionaries containing detection results
        """
        if frame is None:
            return []

        # Run YOLOv8 inference
        results = self.model(frame, conf=self.confidence_threshold, iou=self.iou_threshold)[0]
        
        # Process detections
        detections = []
        for result in results.boxes.data.tolist():
            x1, y1, x2, y2, confidence, class_id = result
            
            # Filter for target classes
            if int(class_id) not in self.target_classes:
                continue
                
            class_name = self.target_classes[int(class_id)]
            
            # Calculate center point
            center_x = (x1 + x2) / 2
            center_y = (y1 + y2) / 2
            
            # Assign ID using tracking
            object_id = self._assign_id(center_x, center_y, x2-x1, y2-y1, class_name)
            
            # Create detection dictionary
            detection = {
                'id': object_id,
                'class': class_name,
                'confidence': confidence,
                'bbox': (int(x1), int(y1), int(x2-x1), int(y2-y1)),
                'center': (center_x, center_y)
            }
            
            detections.append(detection)
            
            # Update track history
            self._update_track_history(object_id, detection)
        
        # Clean up old tracks
        self._cleanup_tracks()
        
        self.frame_count += 1
        return detections

    def _assign_id(self, center_x, center_y, width, height, object_class):
        """
        Assign a consistent ID to an object using tracking.

        Args:
            center_x (float): X-coordinate of object center
            center_y (float): Y-coordinate of object center
            width (float): Width of object bounding box
            height (float): Height of object bounding box
            object_class (str): Class of the object

        Returns:
            int: Unique ID for the object
        """
        # Calculate IoU with existing tracks
        best_iou = 0
        best_track_id = None
        
        for track_id, track in self.tracks.items():
            if track['class'] != object_class:
                continue
                
            # Calculate IoU
            iou = self._calculate_iou(
                (center_x, center_y, width, height),
                (track['center'][0], track['center'][1], track['width'], track['height'])
            )
            
            if iou > best_iou and iou > 0.3:  # IoU threshold for matching
                best_iou = iou
                best_track_id = track_id
        
        if best_track_id is not None:
            # Update existing track
            self.tracks[best_track_id] = {
                'center': (center_x, center_y),
                'width': width,
                'height': height,
                'class': object_class,
                'last_seen': self.frame_count
            }
            return best_track_id
        else:
            # Create new track
            new_id = self.track_counter
            self.track_counter += 1
            self.tracks[new_id] = {
                'center': (center_x, center_y),
                'width': width,
                'height': height,
                'class': object_class,
                'last_seen': self.frame_count
            }
            return new_id

    def _update_track_history(self, track_id, detection):
        """
        Update the history of a track.

        Args:
            track_id (int): ID of the track
            detection (dict): Current detection
        """
        if track_id not in self.track_history:
            self.track_history[track_id] = deque(maxlen=self.max_track_length)
        
        self.track_history[track_id].append({
            'frame': self.frame_count,
            'center': detection['center'],
            'bbox': detection['bbox'],
            'confidence': detection['confidence']
        })

    def _cleanup_tracks(self):
        """
        Remove tracks that haven't been seen for a while.
        """
        current_frame = self.frame_count
        tracks_to_remove = []
        
        for track_id, track in self.tracks.items():
            if current_frame - track['last_seen'] > 30:  # Remove tracks not seen for 30 frames
                tracks_to_remove.append(track_id)
        
        for track_id in tracks_to_remove:
            del self.tracks[track_id]
            if track_id in self.track_history:
                del self.track_history[track_id]

    def _calculate_iou(self, box1, box2):
        """
        Calculate Intersection over Union (IoU) between two bounding boxes.

        Args:
            box1 (tuple): (center_x, center_y, width, height)
            box2 (tuple): (center_x, center_y, width, height)

        Returns:
            float: IoU value
        """
        # Convert center coordinates to box coordinates
        box1_x1 = box1[0] - box1[2] / 2
        box1_y1 = box1[1] - box1[3] / 2
        box1_x2 = box1[0] + box1[2] / 2
        box1_y2 = box1[1] + box1[3] / 2
        
        box2_x1 = box2[0] - box2[2] / 2
        box2_y1 = box2[1] - box2[3] / 2
        box2_x2 = box2[0] + box2[2] / 2
        box2_y2 = box2[1] + box2[3] / 2
        
        # Calculate intersection area
        x1 = max(box1_x1, box2_x1)
        y1 = max(box1_y1, box2_y1)
        x2 = min(box1_x2, box2_x2)
        y2 = min(box1_y2, box2_y2)
        
        if x2 < x1 or y2 < y1:
            return 0.0
            
        intersection = (x2 - x1) * (y2 - y1)
        
        # Calculate union area
        box1_area = box1[2] * box1[3]
        box2_area = box2[2] * box2[3]
        union = box1_area + box2_area - intersection
        
        return intersection / union if union > 0 else 0.0


# Usage example (to be implemented in a script):
# Initialize detector
detector = ObjectDetector(confidence_threshold=0.8, iou_threshold=0.5)

# Process video frames in a loop (e.g., using OpenCV's VideoCapture)
# while True:
#     ret, frame = cap.read()
#     if not ret:
#         break
#     detections = detector.detect(frame)
#     for det in detections:
#         x, y, w, h = det['bbox']
#         cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
#         cv2.putText(frame, f"{det['class']} ID:{det['id']}", (x, y - 10),
#                     cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
#     cv2.imshow("Frame", frame)
#     if cv2.waitKey(1) & 0xFF == ord('q'):
#         break
