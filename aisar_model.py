import numpy as np
import time
from collections import deque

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
        
        # Current state
        self.current_objects = []
        self.current_lanes = []
        self.current_signs = []
        
        # Timestamp of last update
        self.last_update_time = None
        
        # Risk assessment results
        self.collision_risks = []
        self.overall_risk = 0.0
    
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
            dt = max(0.001, current_time - self.last_update_time)  # Avoid division by zero
        self.last_update_time = current_time
        
        # Update current state
        self.current_objects = objects
        self.current_lanes = lanes
        self.current_signs = signs
        
        # Update object history
        for obj in objects:
            obj_id = obj['id']
            if obj_id not in self.object_history:
                self.object_history[obj_id] = deque(maxlen=self.history_length)
            
            # Add object with timestamp
            obj_entry = obj.copy()
            obj_entry['timestamp'] = current_time
            obj_entry['dt'] = dt
            
            # Calculate velocity if possible
            if len(self.object_history[obj_id]) > 0:
                prev_obj = self.object_history[obj_id][-1]
                prev_x, prev_y = prev_obj['center']
                curr_x, curr_y = obj['center']
                
                # Velocity in pixels per second
                vx = (curr_x - prev_x) / dt
                vy = (curr_y - prev_y) / dt
                
                obj_entry['velocity'] = (vx, vy)
                obj_entry['speed'] = np.sqrt(vx**2 + vy**2)
            else:
                obj_entry['velocity'] = (0, 0)
                obj_entry['speed'] = 0
            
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
            
            # Add sign with timestamp
            sign_entry = sign.copy()
            sign_entry['timestamp'] = current_time
            
            self.sign_history[sign_id].append(sign_entry)
        
        # Predict future states and assess risks
        self._predict_future_states()
        self._assess_collision_risks()
    
    def _predict_future_states(self):
        """
        Predict future states of objects based on their history.
        """
        self.future_predictions = {}
        
        for obj_id, history in self.object_history.items():
            if len(history) < 2:
                continue  # Need at least 2 entries to make predictions
            
            # Get the most recent object
            current_obj = history[-1]
            
            # Extract velocity
            vx, vy = current_obj['velocity']
            
            # Simple linear prediction
            future_positions = []
            for i in range(1, self.prediction_horizon + 1):
                # Predict position i frames into the future
                dt_future = 0.033 * i  # Assuming ~30fps
                future_x = current_obj['center'][0] + vx * dt_future
                future_y = current_obj['center'][1] + vy * dt_future
                
                future_positions.append((future_x, future_y))
            
            self.future_predictions[obj_id] = {
                'object_type': current_obj['class'],
                'current_position': current_obj['center'],
                'current_velocity': (vx, vy),
                'future_positions': future_positions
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
                
                # Check if objects are on collision course
                collision_time = None
                collision_point = None
                min_distance = float('inf')
                
                for t in range(len(obj1_pred['future_positions'])):
                    pos1 = obj1_pred['future_positions'][t]
                    pos2 = obj2_pred['future_positions'][t]
                    
                    # Calculate distance between predicted positions
                    distance = np.sqrt((pos1[0] - pos2[0])**2 + (pos1[1] - pos2[1])**2)
                    
                    # Update minimum distance
                    if distance < min_distance:
                        min_distance = distance
                        collision_time = t
                        collision_point = ((pos1[0] + pos2[0]) / 2, (pos1[1] + pos2[1]) / 2)
                
                # Determine risk level based on minimum distance
                risk_level = self._calculate_risk_level(min_distance)
                
                if risk_level > 0:  # Only record non-zero risks
                    collision_risk = {
                        'object1_id': obj1_id,
                        'object2_id': obj2_id,
                        'object1_type': obj1_pred['object_type'],
                        'object2_type': obj2_pred['object_type'],
                        'min_distance': min_distance,
                        'collision_time': collision_time,
                        'collision_point': collision_point,
                        'risk_level': risk_level
                    }
                    
                    self.collision_risks.append(collision_risk)
        
        # Calculate overall risk as maximum of individual risks
        if self.collision_risks:
            self.overall_risk = max(risk['risk_level'] for risk in self.collision_risks)
        else:
            self.overall_risk = 0.0
    
    def _calculate_risk_level(self, distance):
        """
        Calculate risk level based on distance.
        
        Args:
            distance (float): Distance between objects
            
        Returns:
            float: Risk level from 0.0 to 10.0
        """
        # These thresholds would need tuning for real-world use
        if distance < 50:  # Very close
            return 10.0
        elif distance < 100:
            return 7.0
        elif distance < 150:
            return 5.0
        elif distance < 200:
            return 3.0
        elif distance < 250:
            return 1.0
        else:
            return 0.0
    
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
        return self.overall_risk
    
    def get_object_velocities(self):
        """
        Get velocities of tracked objects.
        
        Returns:
            dict: Dict mapping object_id to velocity
        """
        velocities = {}
        
        for obj_id, history in self.object_history.items():
            if history:  # Check if history exists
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