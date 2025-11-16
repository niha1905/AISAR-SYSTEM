import cv2
import numpy as np

class Visualizer:
    """
    Handles visualization of detection and analysis results.
    """
    
    def __init__(self):
        """
        Initialize the visualizer with color schemes and visual parameters.
        """
        # Color schemes (BGR format)
        self.colors = {
            # Object colors by class
            'car': (0, 255, 0),  # Green
            'truck': (0, 215, 255),  # Yellow
            'bus': (0, 165, 255),  # Orange
            'motorcycle': (0, 127, 255),  # Orange-red
            'bicycle': (0, 0, 255),  # Red
            'person': (255, 0, 0),  # Blue
            
            # Lane colors
            'left_lane': (255, 191, 0),  # Deep sky blue
            'right_lane': (255, 191, 0),  # Deep sky blue
            'center_line': (0, 215, 255),  # Yellow
            
            # Risk colors
            'high_risk': (0, 0, 255),  # Red
            'medium_risk': (0, 165, 255),  # Orange
            'low_risk': (0, 255, 255)  # Yellow
        }
        
        # Default color for unknown classes
        self.default_color = (255, 255, 255)  # White
        
        # Line and text parameters
        self.line_thickness = 2
        self.text_thickness = 1
        self.text_scale = 0.5
        self.text_font = cv2.FONT_HERSHEY_SIMPLEX
    
    def draw_objects(self, frame, objects):
        """
        Draw bounding boxes and labels for detected objects.
        
        Args:
            frame (numpy.ndarray): The frame to draw on
            objects (list): List of dictionaries containing object detection results
            
        Returns:
            numpy.ndarray: Frame with objects visualized
        """
        frame_with_objects = frame.copy()
        
        for obj in objects:
            # Get bounding box
            x, y, w, h = obj['bbox']
            
            # Get class and color
            class_name = obj['class']
            color = self.colors.get(class_name, self.default_color)
            
            # Draw bounding box
            cv2.rectangle(
                frame_with_objects,
                (x, y),
                (x + w, y + h),
                color,
                self.line_thickness
            )
            
            # Prepare label with ID and confidence
            confidence = obj['confidence']
            label = f"{class_name} #{obj['id']} ({confidence:.2f})"
            
            # Get text size for background
            (text_width, text_height), _ = cv2.getTextSize(
                label, self.text_font, self.text_scale, self.text_thickness
            )
            
            # Draw label background
            cv2.rectangle(
                frame_with_objects,
                (x, y - text_height - 5),
                (x + text_width, y),
                color,
                -1  # Fill rectangle
            )
            
            # Draw label text
            cv2.putText(
                frame_with_objects,
                label,
                (x, y - 5),
                self.text_font,
                self.text_scale,
                (0, 0, 0),  # Black text
                self.text_thickness
            )
        
        return frame_with_objects
    
    def draw_lanes(self, frame, lanes):
        """
        Draw lane markings and center line.
        
        Args:
            frame (numpy.ndarray): The frame to draw on
            lanes (list): List of dictionaries containing lane detection results
            
        Returns:
            numpy.ndarray: Frame with lanes visualized
        """
        frame_with_lanes = frame.copy()
        
        for lane in lanes:
            lane_type = lane['type']
            
            if lane_type == 'left' or lane_type == 'right':
                # Get line points
                points = lane['points']
                
                if len(points) >= 2:
                    # Get color
                    color = self.colors['left_lane'] if lane_type == 'left' else self.colors['right_lane']
                    
                    # Draw line
                    cv2.line(
                        frame_with_lanes,
                        points[0],
                        points[1],
                        color,
                        self.line_thickness
                    )
            
            elif lane_type == 'center':
                # Draw center position
                center_pos = lane['position']
                frame_height = frame.shape[0]
                
                # Draw vertical line at center
                cv2.line(
                    frame_with_lanes,
                    (center_pos, frame_height),
                    (center_pos, frame_height - frame_height//3),
                    self.colors['center_line'],
                    1  # Thinner line for center
                )
                
                # Draw horizontal line at bottom to indicate lane width
                width = lane['width']
                left_x = center_pos - width//2
                right_x = center_pos + width//2
                
                cv2.line(
                    frame_with_lanes,
                    (left_x, frame_height - 30),
                    (right_x, frame_height - 30),
                    self.colors['center_line'],
                    1
                )
                
                # Add label
                label = f"Lane Width: {width}px"
                cv2.putText(
                    frame_with_lanes,
                    label,
                    (center_pos - 70, frame_height - 10),
                    self.text_font,
                    self.text_scale,
                    self.colors['center_line'],
                    self.text_thickness
                )
        
        return frame_with_lanes
    
    def draw_risks(self, frame, risks):
        """
        Visualize risk assessments.
        
        Args:
            frame (numpy.ndarray): The frame to draw on
            risks (list): List of dictionaries containing risk assessment results
            
        Returns:
            numpy.ndarray: Frame with risks visualized
        """
        frame_with_risks = frame.copy()
        
        for risk in risks:
            risk_type = risk['type']
            risk_level = risk['level']
            
            # Get color based on risk level
            color = self.colors.get(f"{risk_level}_risk", self.default_color)
            
            if risk_type == 'proximity':
                # Draw line between objects
                obj_ids = risk['objects']
                
                # This would require finding the objects with these IDs
                # For now, draw a warning at the top of the screen
                label = f"Proximity Risk: {risk_level.upper()} between objects #{obj_ids[0]} and #{obj_ids[1]}"
                
                # Add to log at the top
                self._add_risk_log(frame_with_risks, label, color)
            
            elif risk_type == 'lane_deviation':
                # Add to log at the top
                obj_id = risk['object']
                deviation = risk['deviation']
                label = f"Lane Deviation: {risk_level.upper()} for object #{obj_id} ({deviation:.2f})"
                
                self._add_risk_log(frame_with_risks, label, color)
        
        return frame_with_risks
    
    def _add_risk_log(self, frame, label, color):
        """
        Add a risk warning log at the top of the frame.
        
        Args:
            frame (numpy.ndarray): The frame to draw on
            label (str): The log message
            color (tuple): BGR color tuple
        """
        # Get current risk logs
        if not hasattr(self, 'risk_logs'):
            self.risk_logs = []
        
        # Add new log
        self.risk_logs.append((label, color))
        
        # Keep only the last 3 logs
        if len(self.risk_logs) > 3:
            self.risk_logs.pop(0)
        
        # Draw logs at the top
        for i, (log, log_color) in enumerate(self.risk_logs):
            y_pos = 30 + i * 25
            
            # Draw background
            (text_width, text_height), _ = cv2.getTextSize(
                log, self.text_font, self.text_scale, self.text_thickness
            )
            
            cv2.rectangle(
                frame,
                (10, y_pos - text_height - 5),
                (10 + text_width, y_pos + 5),
                log_color,
                -1  # Fill rectangle
            )
            
            # Draw text
            cv2.putText(
                frame,
                log,
                (10, y_pos),
                self.text_font,
                self.text_scale,
                (255, 255, 255),  # White text
                self.text_thickness
            )
