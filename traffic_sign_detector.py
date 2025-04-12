import cv2
import numpy as np
import os
from utils import draw_text_with_background

class TrafficSignDetector:
    """
    Handles traffic sign detection and recognition in video frames.
    """
    
    def __init__(self, confidence_threshold=0.5):
        """
        Initialize traffic sign detector with model and parameters.
        
        Args:
            confidence_threshold (float): Minimum confidence score for detections
        """
        self.confidence_threshold = confidence_threshold
        
        # Common traffic sign colors for color segmentation
        self.red_lower = np.array([0, 100, 100])
        self.red_upper = np.array([10, 255, 255])
        self.red_lower2 = np.array([160, 100, 100])  # Red wraps around in HSV
        self.red_upper2 = np.array([180, 255, 255])
        
        self.blue_lower = np.array([100, 100, 100])
        self.blue_upper = np.array([130, 255, 255])
        
        self.yellow_lower = np.array([20, 100, 100])
        self.yellow_upper = np.array([40, 255, 255])
        
        # Basic templates for sign shapes (not used for actual detection, just classification)
        self.sign_classes = {
            'stop': 'octagon',
            'yield': 'triangle',
            'speed_limit': 'circle',
            'crosswalk': 'rectangle',
            'no_entry': 'circle'
        }
        
        # For tracking signs between frames
        self.previous_signs = []
        self.sign_ids = {}
        self.next_id = 1
    
    def detect(self, frame):
        """
        Detect traffic signs in a single frame.
        
        Args:
            frame (numpy.ndarray): The frame to analyze
            
        Returns:
            list: List of dictionaries containing sign detection results
        """
        # Since we don't have a proper sign detection model, use basic CV techniques
        height, width, _ = frame.shape
        
        # Convert to HSV for better color segmentation
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        # Extract potential traffic sign regions by color segmentation
        # Red mask (with 2 ranges because red wraps around in HSV)
        red_mask1 = cv2.inRange(hsv, self.red_lower, self.red_upper)
        red_mask2 = cv2.inRange(hsv, self.red_lower2, self.red_upper2)
        red_mask = cv2.bitwise_or(red_mask1, red_mask2)
        
        # Blue mask
        blue_mask = cv2.inRange(hsv, self.blue_lower, self.blue_upper)
        
        # Yellow mask
        yellow_mask = cv2.inRange(hsv, self.yellow_lower, self.yellow_upper)
        
        # Combine masks
        combined_mask = cv2.bitwise_or(red_mask, blue_mask)
        combined_mask = cv2.bitwise_or(combined_mask, yellow_mask)
        
        # Apply morphological operations to enhance the mask
        kernel = np.ones((5, 5), np.uint8)
        combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel)
        combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_OPEN, kernel)
        
        # Find contours in the mask
        contours, _ = cv2.findContours(combined_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Filter contours by size and analyze their shape
        detections = []
        for contour in contours:
            # Filter out small contours
            if cv2.contourArea(contour) < 400:  # Adjust threshold as needed
                continue
            
            # Get bounding box
            x, y, w, h = cv2.boundingRect(contour)
            
            # Calculate approximate polygon
            epsilon = 0.04 * cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, epsilon, True)
            
            # Determine sign type based on shape
            sign_type = self._classify_shape(approx, contour)
            
            # Assign a sign value (e.g., speed limit number)
            sign_value = self._extract_sign_value(frame, x, y, w, h, sign_type)
            
            # Assign a confidence score (somewhat arbitrary for this simple detector)
            confidence = 0.6  # Base confidence
            
            # Adjust confidence based on area and aspect ratio
            area = cv2.contourArea(contour)
            aspect_ratio = float(w) / h
            
            # Higher confidence for larger areas and more standard aspect ratios
            if area > 1000:
                confidence += 0.1
            if 0.8 < aspect_ratio < 1.2:  # Close to square
                confidence += 0.1
            
            # Skip if confidence is too low
            if confidence < self.confidence_threshold:
                continue
            
            # Calculate center of sign
            center_x = x + w//2
            center_y = y + h//2
            
            # Assign ID based on spatial proximity to previously detected signs
            sign_id = self._assign_id(center_x, center_y, w, h, sign_type)
            
            # Create detection dictionary
            detection = {
                'id': sign_id,
                'type': sign_type,
                'value': sign_value,
                'confidence': confidence,
                'bbox': (x, y, w, h),
                'center': (center_x, center_y)
            }
            
            detections.append(detection)
        
        # Update previous signs for the next frame
        self.previous_signs = [
            {
                'id': d['id'],
                'type': d['type'],
                'center': d['center'],
                'bbox': d['bbox']
            }
            for d in detections
        ]
        
        return detections
    
    def _classify_shape(self, approx, contour):
        """
        Classify traffic sign by shape.
        
        Args:
            approx: Approximated polygon
            contour: Contour of the potential sign
            
        Returns:
            str: Predicted sign type
        """
        num_vertices = len(approx)
        
        # Octagon (stop sign)
        if 7 <= num_vertices <= 9:
            return 'stop'
        
        # Triangle (yield sign)
        elif num_vertices == 3:
            return 'yield'
        
        # Circle (speed limit, no entry)
        elif num_vertices >= 8:
            # Check if it's actually circular
            area = cv2.contourArea(contour)
            perimeter = cv2.arcLength(contour, True)
            circularity = 4 * np.pi * area / (perimeter * perimeter)
            
            if circularity > 0.7:  # Closer to a perfect circle
                return 'speed_limit'  # Default circular sign
        
        # Rectangle/Square (information signs)
        elif num_vertices == 4:
            return 'crosswalk'
        
        # Default to unknown
        return 'unknown'
    
    def _extract_sign_value(self, frame, x, y, w, h, sign_type):
        """
        Extract the value from a detected sign (e.g., speed limit number).
        
        Args:
            frame: Original frame
            x, y, w, h: Bounding box coordinates
            sign_type: Type of sign detected
            
        Returns:
            str: Extracted value or None
        """
        # In a real system, this would use OCR to read text from the sign
        # For this demo, we'll return placeholder values
        
        if sign_type == 'speed_limit':
            # For demonstration, randomly assign a realistic speed limit
            speeds = [25, 30, 35, 40, 45, 50, 55, 65]
            return str(speeds[np.random.randint(0, len(speeds))])
        elif sign_type == 'stop':
            return 'STOP'
        elif sign_type == 'yield':
            return 'YIELD'
        elif sign_type == 'crosswalk':
            return 'CROSSWALK'
        else:
            return None
    
    def _assign_id(self, center_x, center_y, width, height, sign_type):
        """
        Assign a consistent ID to a sign based on its position and type.
        
        Args:
            center_x, center_y: Center coordinates of the sign
            width, height: Dimensions of the sign
            sign_type: Type of the sign
            
        Returns:
            int: Unique ID for the sign
        """
        # Check if the sign matches any previously detected sign
        for prev_sign in self.previous_signs:
            prev_x, prev_y = prev_sign['center']
            prev_width, prev_height = prev_sign['bbox'][2], prev_sign['bbox'][3]
            
            # Calculate distance between centers
            distance = np.sqrt((center_x - prev_x)**2 + (center_y - prev_y)**2)
            
            # If the distance is small enough and type matches, consider it the same sign
            max_distance = max(width, height) * 0.5  # Adjust threshold as needed
            
            if distance < max_distance and prev_sign['type'] == sign_type:
                return prev_sign['id']
        
        # If no match found, assign a new ID
        new_id = self.next_id
        self.next_id += 1
        return new_id
    
    def visualize(self, frame, detections):
        """
        Visualize detected traffic signs on the frame.
        
        Args:
            frame: Frame to draw on
            detections: List of sign detections
            
        Returns:
            numpy.ndarray: Frame with visualizations
        """
        for detection in detections:
            x, y, w, h = detection['bbox']
            sign_type = detection['type']
            sign_value = detection['value']
            confidence = detection['confidence']
            
            # Choose color based on sign type
            color = (0, 0, 255)  # Default red
            if sign_type == 'stop':
                color = (0, 0, 255)  # Red
            elif sign_type == 'yield':
                color = (0, 255, 255)  # Yellow
            elif sign_type == 'speed_limit':
                color = (255, 0, 0)  # Blue
            elif sign_type == 'crosswalk':
                color = (0, 255, 0)  # Green
            
            # Draw bounding box
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            
            # Draw label
            label = f"{sign_type}"
            if sign_value:
                label += f": {sign_value}"
            label += f" ({confidence:.2f})"
            
            draw_text_with_background(frame, label, (x, y - 10), color=color)
        
        return frame