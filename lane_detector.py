import cv2
import numpy as np

class LaneDetector:
    """
    Handles lane detection in video frames using computer vision techniques.
    """
    
    def __init__(self, confidence_threshold=0.5):
        """
        Initialize lane detector with parameters.
        
        Args:
            confidence_threshold (float): Minimum confidence score for lane detections
        """
        self.confidence_threshold = confidence_threshold
        
        # Image processing parameters
        self.gaussian_kernel_size = (5, 5)
        self.canny_low_threshold = 50
        self.canny_high_threshold = 150
        
        # Hough transform parameters
        self.rho = 1  # Distance resolution in pixels
        self.theta = np.pi/180  # Angular resolution in radians
        self.hough_threshold = 30  # Minimum number of votes
        self.min_line_length = 40  # Minimum line length
        self.max_line_gap = 25  # Maximum allowed gap between line segments
        
        # Lane tracking parameters
        self.left_lane = []
        self.right_lane = []
        self.lane_history = []
        self.max_history = 10
    
    def detect(self, frame):
        """
        Detect lanes in a single frame.
        
        Args:
            frame (numpy.ndarray): The frame to analyze
            
        Returns:
            list: List of dictionaries containing lane detection results
        """
        # Copy the frame
        height, width, _ = frame.shape
        
        # Define region of interest (ROI) - lower half of the frame
        roi_vertices = np.array([
            [(0, height), (0, height * 0.6), (width, height * 0.6), (width, height)]
        ], dtype=np.int32)
        
        # Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Apply Gaussian blur
        blurred = cv2.GaussianBlur(gray, self.gaussian_kernel_size, 0)
        
        # Apply Canny edge detection
        edges = cv2.Canny(blurred, self.canny_low_threshold, self.canny_high_threshold)
        
        # Create mask for region of interest
        mask = np.zeros_like(edges)
        cv2.fillPoly(mask, roi_vertices, 255)
        masked_edges = cv2.bitwise_and(edges, mask)
        
        # Apply Hough transform to detect lines
        lines = cv2.HoughLinesP(
            masked_edges, self.rho, self.theta, self.hough_threshold,
            np.array([]), self.min_line_length, self.max_line_gap
        )
        
        # Process lines if any are detected
        if lines is None:
            # No lines detected, return empty result
            return []
        
        # Separate lines into left and right based on slope
        left_lines = []
        right_lines = []
        
        for line in lines:
            x1, y1, x2, y2 = line[0]
            
            # Skip nearly horizontal lines
            if abs(x2 - x1) < 1:  # Avoid division by zero
                continue
                
            # Calculate slope
            slope = (y2 - y1) / (x2 - x1)
            
            # Filter based on slope
            if abs(slope) < 0.1:  # Skip almost horizontal lines
                continue
                
            if slope < 0:  # Negative slope = left lane
                left_lines.append(line[0])
            else:  # Positive slope = right lane
                right_lines.append(line[0])
        
        # Fit left and right lane lines
        left_lane = self._fit_lane(left_lines, height, width, is_left=True)
        right_lane = self._fit_lane(right_lines, height, width, is_left=False)
        
        # Smooth lane lines using history
        left_lane = self._smooth_lane(left_lane, True)
        right_lane = self._smooth_lane(right_lane, False)
        
        # Store current lanes
        self.left_lane = left_lane
        self.right_lane = right_lane
        
        # Add to history for smoothing
        self.lane_history.append((left_lane, right_lane))
        if len(self.lane_history) > self.max_history:
            self.lane_history.pop(0)
        
        # Calculate lane center and width if both lanes are detected
        lane_center = None
        lane_width = None
        
        if left_lane and right_lane:
            # Calculate lane center at the bottom of the frame
            left_x = int(left_lane[0] + left_lane[2] * (height - left_lane[1]) / left_lane[3])
            right_x = int(right_lane[0] + right_lane[2] * (height - right_lane[1]) / right_lane[3])
            
            lane_center = (left_x + right_x) // 2
            lane_width = right_x - left_x
        
        # Format results
        lanes = []
        
        if left_lane:
            lanes.append({
                'type': 'left',
                'points': self._line_to_points(left_lane, height),
                'confidence': 0.9 if len(left_lines) > 5 else 0.7
            })
        
        if right_lane:
            lanes.append({
                'type': 'right',
                'points': self._line_to_points(right_lane, height),
                'confidence': 0.9 if len(right_lines) > 5 else 0.7
            })
        
        if lane_center and lane_width:
            lanes.append({
                'type': 'center',
                'position': lane_center,
                'width': lane_width,
                'confidence': 0.8
            })
        
        return lanes
    
    def _fit_lane(self, lines, height, width, is_left=True):
        """
        Fit a line to represent a lane.
        
        Args:
            lines (list): List of line segments
            height (int): Frame height
            width (int): Frame width
            is_left (bool): Whether this is the left lane
            
        Returns:
            tuple: (x, y, dx, dy) line parameters or None if no valid line
        """
        if not lines:
            return None
        
        # Extract points
        x_values = []
        y_values = []
        
        for line in lines:
            x1, y1, x2, y2 = line
            x_values.extend([x1, x2])
            y_values.extend([y1, y2])
        
        # Fit line using np.polyfit
        try:
            parameters = np.polyfit(y_values, x_values, 1)
            slope = parameters[0]
            intercept = parameters[1]
        except:
            # Not enough points or other numerical issues
            return None
        
        # Verify slope direction
        if (is_left and slope > 0) or (not is_left and slope < 0):
            return None
        
        # Line representation: (x, y, dx, dy)
        # We'll use bottom of frame (y=height) as reference
        y = height
        x = slope * y + intercept
        
        # Line direction
        dy = -1  # Going upward
        dx = -slope * dy  # Corresponding x movement
        
        # Check if the line is in a reasonable position
        if is_left and (x < 0 or x > width/2):
            return None
        if not is_left and (x < width/2 or x > width):
            return None
        
        return (x, y, dx, dy)
    
    def _line_to_points(self, line, height):
        """
        Convert line parameters to points for visualization.
        
        Args:
            line (tuple): (x, y, dx, dy) line parameters
            height (int): Frame height
            
        Returns:
            list: [(x1, y1), (x2, y2)] points for line visualization
        """
        if not line:
            return []
            
        x, y, dx, dy = line
        
        # Determine a reasonable length for the line (about 1/3 of the frame height)
        length = height // 3
        
        # Calculate factor to scale dx, dy to achieve desired length
        factor = length / np.sqrt(dx*dx + dy*dy)
        
        # Calculate end points
        x1 = int(x)
        y1 = int(y)
        x2 = int(x + dx * factor)
        y2 = int(y + dy * factor)
        
        return [(x1, y1), (x2, y2)]
    
    def _smooth_lane(self, current_lane, is_left):
        """
        Smooth lane detection using history to reduce jitter.
        
        Args:
            current_lane (tuple): Current lane parameters or None
            is_left (bool): Whether this is the left lane
            
        Returns:
            tuple: Smoothed lane parameters or None
        """
        if not self.lane_history:
            return current_lane
        
        # Collect valid lanes from history
        valid_lanes = []
        
        for left, right in self.lane_history:
            lane = left if is_left else right
            if lane:
                valid_lanes.append(lane)
        
        # Add current lane if valid
        if current_lane:
            valid_lanes.append(current_lane)
        
        # If no valid lanes found
        if not valid_lanes:
            return None
        
        # Average lane parameters
        x_sum = sum(lane[0] for lane in valid_lanes)
        y_sum = sum(lane[1] for lane in valid_lanes)
        dx_sum = sum(lane[2] for lane in valid_lanes)
        dy_sum = sum(lane[3] for lane in valid_lanes)
        
        count = len(valid_lanes)
        
        return (x_sum/count, y_sum/count, dx_sum/count, dy_sum/count)
