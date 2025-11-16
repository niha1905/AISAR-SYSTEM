import numpy as np
import time
from collections import deque
from filterpy.kalman import KalmanFilter

class AISARModel:
    """
    AI Situational Awareness and Response (AISAR) Model.
    Maintains situational awareness and predicts future states based on object detection,
    lane detection, and traffic sign recognition results.
    """
    
    def __init__(self, history_length=30, prediction_horizon=10):
        """
        Initialize the AISAR model.
        
        Args:
            history_length (int): Number of frames to keep in history
            prediction_horizon (int): Number of frames to predict into the future
        """
        self.history_length = history_length
        self.prediction_horizon = prediction_horizon
        
        # History of objects, lanes, and signs
        self.object_history = {}  # Dict mapping object_id to deque of positions
        self.lane_history = deque(maxlen=history_length)
        self.sign_history = {}  # Dict mapping sign_id to deque of detections
        
        # Kalman Filters for object tracking
        self.kalman_filters = {}
        
        # Current state
        self.current_objects = []
        self.current_lanes = []
        self.current_signs = []
        
        # Timestamp of last update
        self.last_update_time = None
        
        # Risk assessment results
        self.collision_risks = []
        self.overall_risk = 0.0
        
        # Risk factors weights
        self.risk_weights = {
            'proximity': 0.4,
            'velocity': 0.3,
            'lane_deviation': 0.2,
            'sign_violation': 0.1
        }
    
    def _initialize_kalman_filter(self, object_id, initial_state):
        """
        Initialize a Kalman Filter for an object.
        
        Args:
            object_id (int): ID of the object
            initial_state (tuple): Initial (x, y) position
        """
        kf = KalmanFilter(dim_x=4, dim_z=2)  # 4D state: [x, y, vx, vy], 2D measurement: [x, y]
        
        # State transition matrix
        kf.F = np.array([[1, 0, 1, 0],
                        [0, 1, 0, 1],
                        [0, 0, 1, 0],
                        [0, 0, 0, 1]])
        
        # Measurement function
        kf.H = np.array([[1, 0, 0, 0],
                        [0, 1, 0, 0]])
        
        # Initial state
        kf.x = np.array([initial_state[0], initial_state[1], 0, 0])
        
        # Covariance matrices
        kf.P *= 1000.  # Initial uncertainty
        kf.R = np.eye(2) * 5  # Measurement noise
        kf.Q = np.eye(4) * 0.1  # Process noise
        
        self.kalman_filters[object_id] = kf
    
    def update(self, objects, lanes, signs):
        """
        Update the model with new detection results.
        
        Args:
            objects (list): List of detected objects
            lanes (list): List of detected lanes
            signs (list): List of detected traffic signs
        """
        # Calculate time delta since last update
        current_time = time.time()
        dt = 0.033  # Default to ~30fps
        if self.last_update_time:
            dt = max(0.001, current_time - self.last_update_time)
        self.last_update_time = current_time
        
        # Update current state
        self.current_objects = objects
        self.current_lanes = lanes
        self.current_signs = signs
        
        # Update object tracking with Kalman Filters
        for obj in objects:
            obj_id = obj['id']
            center = obj['center']
            
            if obj_id not in self.kalman_filters:
                self._initialize_kalman_filter(obj_id, center)
            
            # Update Kalman Filter
            kf = self.kalman_filters[obj_id]
            kf.predict()
            kf.update(np.array(center))
            
            # Get filtered state
            filtered_state = kf.x
            
            # Update object history
            if obj_id not in self.object_history:
                self.object_history[obj_id] = deque(maxlen=self.history_length)
            
            obj_entry = obj.copy()
            obj_entry['timestamp'] = current_time
            obj_entry['dt'] = dt
            obj_entry['filtered_position'] = (filtered_state[0], filtered_state[1])
            obj_entry['velocity'] = (filtered_state[2], filtered_state[3])
            obj_entry['speed'] = np.sqrt(filtered_state[2]**2 + filtered_state[3]**2)
            
            self.object_history[obj_id].append(obj_entry)
        
        # Update lane history
        lane_entry = {
            'lanes': lanes,
            'timestamp': current_time
        }
        self.lane_history.append(lane_entry)
        
        # Update sign history
        for sign in signs:
            sign_id = sign['id']
            if sign_id not in self.sign_history:
                self.sign_history[sign_id] = deque(maxlen=self.history_length)
            
            sign_entry = sign.copy()
            sign_entry['timestamp'] = current_time
            self.sign_history[sign_id].append(sign_entry)
        
        # Predict future states and assess risks
        self._predict_future_states()
        self._assess_collision_risks()
    
    def _predict_future_states(self):
        """
        Predict future states of objects using Kalman Filters.
        """
        self.future_predictions = {}
        
        for obj_id, kf in self.kalman_filters.items():
            if obj_id not in self.object_history:
                continue
                
            current_obj = self.object_history[obj_id][-1]
            
            # Get current state from Kalman Filter
            state = kf.x.copy()
            
            # Predict future positions
            future_positions = []
            for i in range(1, self.prediction_horizon + 1):
                # Predict state i frames into the future
                dt_future = 0.033 * i  # Assuming ~30fps
                
                # State transition
                state = kf.F @ state
                
                # Add process noise
                state += np.random.multivariate_normal(
                    np.zeros(4),
                    kf.Q * dt_future
                )
                
                future_positions.append((state[0], state[1]))
            
            self.future_predictions[obj_id] = {
                'object_type': current_obj['class'],
                'current_position': current_obj['filtered_position'],
                'current_velocity': current_obj['velocity'],
                'current_speed': current_obj['speed'],
                'future_positions': future_positions,
                'prediction_uncertainty': kf.P[:2, :2]  # Position uncertainty
            }
    
    def _assess_collision_risks(self):
        """
        Assess collision risks based on predicted future states.
        """
        self.collision_risks = []
        
        # Check for potential collisions between objects
        object_ids = list(self.future_predictions.keys())
        
        for i in range(len(object_ids)):
            for j in range(i + 1, len(object_ids)):
                obj1_id = object_ids[i]
                obj2_id = object_ids[j]
                
                obj1_pred = self.future_predictions[obj1_id]
                obj2_pred = self.future_predictions[obj2_id]
                
                # Calculate risk based on multiple factors
                risk_factors = {
                    'proximity': 0.0,
                    'velocity': 0.0,
                    'lane_deviation': 0.0,
                    'sign_violation': 0.0
                }
                
                # Calculate minimum distance and time to collision
                min_distance = float('inf')
                collision_time = None
                
                for t in range(len(obj1_pred['future_positions'])):
                    pos1 = obj1_pred['future_positions'][t]
                    pos2 = obj2_pred['future_positions'][t]
                    
                    distance = np.sqrt((pos1[0] - pos2[0])**2 + (pos1[1] - pos2[1])**2)
                    
                    if distance < min_distance:
                        min_distance = distance
                        collision_time = t
                
                # Calculate proximity risk
                risk_factors['proximity'] = self._calculate_proximity_risk(min_distance)
                
                # Calculate velocity risk
                speed1 = obj1_pred['current_speed']
                speed2 = obj2_pred['current_speed']
                risk_factors['velocity'] = self._calculate_velocity_risk(speed1, speed2)
                
                # Calculate lane deviation risk
                if self.current_lanes:
                    risk_factors['lane_deviation'] = self._calculate_lane_deviation_risk(
                        obj1_pred['current_position'],
                        obj2_pred['current_position']
                    )
                
                # Calculate overall risk
                overall_risk = sum(weight * risk_factors[factor] 
                                 for factor, weight in self.risk_weights.items())
                
                if overall_risk > 0:
                    collision_risk = {
                        'object1_id': obj1_id,
                        'object2_id': obj2_id,
                        'object1_type': obj1_pred['object_type'],
                        'object2_type': obj2_pred['object_type'],
                        'min_distance': min_distance,
                        'collision_time': collision_time,
                        'risk_factors': risk_factors,
                        'overall_risk': overall_risk
                    }
                    
                    self.collision_risks.append(collision_risk)
        
        # Calculate overall risk as weighted average of individual risks
        if self.collision_risks:
            self.overall_risk = sum(risk['overall_risk'] for risk in self.collision_risks) / len(self.collision_risks)
        else:
            self.overall_risk = 0.0
    
    def _calculate_proximity_risk(self, distance):
        """
        Calculate risk based on proximity.
        
        Args:
            distance (float): Distance between objects
            
        Returns:
            float: Risk score from 0.0 to 1.0
        """
        if distance < 50:
            return 1.0
        elif distance < 100:
            return 0.8
        elif distance < 150:
            return 0.6
        elif distance < 200:
            return 0.4
        elif distance < 250:
            return 0.2
        else:
            return 0.0
    
    def _calculate_velocity_risk(self, speed1, speed2):
        """
        Calculate risk based on relative velocities.
        
        Args:
            speed1 (float): Speed of first object
            speed2 (float): Speed of second object
            
        Returns:
            float: Risk score from 0.0 to 1.0
        """
        speed_diff = abs(speed1 - speed2)
        if speed_diff > 30:
            return 1.0
        elif speed_diff > 20:
            return 0.8
        elif speed_diff > 10:
            return 0.6
        elif speed_diff > 5:
            return 0.4
        else:
            return 0.2
    
    def _calculate_lane_deviation_risk(self, pos1, pos2):
        """
        Calculate risk based on lane deviation.
        
        Args:
            pos1 (tuple): Position of first object
            pos2 (tuple): Position of second object
            
        Returns:
            float: Risk score from 0.0 to 1.0
        """
        if not self.current_lanes:
            return 0.0
            
        # Calculate distance from nearest lane
        min_distance = float('inf')
        for lane in self.current_lanes:
            lane_center = lane.get('center', (0, 0))
            distance1 = np.sqrt((pos1[0] - lane_center[0])**2 + (pos1[1] - lane_center[1])**2)
            distance2 = np.sqrt((pos2[0] - lane_center[0])**2 + (pos2[1] - lane_center[1])**2)
            min_distance = min(min_distance, distance1, distance2)
        
        if min_distance > 50:
            return 1.0
        elif min_distance > 30:
            return 0.7
        elif min_distance > 20:
            return 0.4
        else:
            return 0.2
    
    def get_collision_risks(self):
        """
        Get assessed collision risks.
        
        Returns:
            list: List of collision risk assessments
        """
        return self.collision_risks
    
    def get_overall_risk(self):
        """
        Get overall risk level.
        
        Returns:
            float: Overall risk level from 0.0 to 10.0
        """
        # Scale the risk from 0-1 to 0-10 for consistency with the UI expectations
        return self.overall_risk * 10.0
    
    def get_object_velocities(self):
        """
        Get velocities of tracked objects.
        
        Returns:
            dict: Dict mapping object_id to velocity
        """
        velocities = {}
        
        for obj_id, history in self.object_history.items():
            if history:
                velocities[obj_id] = history[-1].get('velocity', (0, 0))
        
        return velocities
    
    def get_predicted_trajectories(self):
        """
        Get predicted trajectories of objects.
        
        Returns:
            dict: Dict mapping object_id to list of future positions
        """
        trajectories = {}
        
        for obj_id, prediction in self.future_predictions.items():
            trajectories[obj_id] = prediction['future_positions']
        
        return trajectories