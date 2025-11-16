import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import deque
import time

class SHNNModel:
    """
    Self-Healing Neural Network (SHNN) Model for driving decision making.
    Makes real-time driving decisions based on current state and predictions.
    """
    
    def __init__(self, input_size=10, hidden_size=64, output_size=5, history_length=30, learning_rate=0.001, error_threshold=0.2):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.history_length = history_length
        self.learning_rate = learning_rate  # New parameter
        self.error_threshold = error_threshold  # New parameter
    
    # Initialize neural network
        self.network = nn.Sequential(
        nn.Linear(input_size, hidden_size),
        nn.ReLU(),
        nn.Linear(hidden_size, hidden_size),
        nn.ReLU(),
        nn.Linear(hidden_size, output_size)
    )
    
    # Initialize optimizer
        self.optimizer = torch.optim.Adam(self.network.parameters(), lr=self.learning_rate)
    
    # State history
        self.state_history = deque(maxlen=history_length)
        self.action_history = deque(maxlen=history_length)
        self.reward_history = deque(maxlen=history_length)
    
    # Risk management parameters
        self.risk_thresholds = {'high': 0.7, 'medium': 0.4, 'low': 0.2}
        self.action_map = {0: 'maintain_speed', 1: 'decelerate', 2: 'accelerate', 3: 'change_lane_left', 4: 'change_lane_right'}
        self.risk_mitigation = {
        'high': {'maintain_speed': 0.0, 'decelerate': 0.8, 'accelerate': 0.0, 'change_lane_left': 0.1, 'change_lane_right': 0.1},
        'medium': {'maintain_speed': 0.2, 'decelerate': 0.5, 'accelerate': 0.0, 'change_lane_left': 0.15, 'change_lane_right': 0.15},
        'low': {'maintain_speed': 0.5, 'decelerate': 0.2, 'accelerate': 0.1, 'change_lane_left': 0.1, 'change_lane_right': 0.1},
    }
    
    # Self-healing parameters
        self.performance_threshold = 0.6
        self.adaptation_rate = 0.01
        self.last_performance = 0.0
        self.last_update_time = None

    
    def _prepare_state(self, current_state, predictions, risk_assessment):
        features = []
        features.append(risk_assessment.get('overall_risk', 0.0))
        features.append(len(current_state.get('objects', [])))
        distances = [obj.get('distance', 0) for obj in current_state.get('objects', [])]
        features.append(np.mean(distances) if distances else 0.0)
        features.append(len(current_state.get('lanes', [])))
        deviations = [lane.get('deviation', 0) for lane in current_state.get('lanes', [])]
        features.append(np.mean(deviations) if deviations else 0.0)
        uncertainties = [pred.get('uncertainty', 0) for pred in predictions.get('future_positions', [])]
        features.append(np.mean(uncertainties) if uncertainties else 0.0)
        velocity = current_state.get('velocity', [0.0, 0.0])
        features.extend(velocity)
        features.append(np.linalg.norm(velocity))
        if len(features) < self.input_size:
            features.extend([0.0] * (self.input_size - len(features)))
        return torch.FloatTensor(features[:self.input_size])
    
    def update(self, current_state, predictions, risk_assessment):
        current_time = time.time()
        dt = max(0.001, current_time - self.last_update_time) if self.last_update_time else 0.033
        self.last_update_time = current_time
        
        state_tensor = self._prepare_state(current_state, predictions, risk_assessment)
        with torch.no_grad():
            action_probs = F.softmax(self.network(state_tensor), dim=0)
        
        risk_level = risk_assessment.get('overall_risk', 0.0)
        mitigation = (
            self.risk_mitigation['high'] if risk_level > self.risk_thresholds['high'] else
            self.risk_mitigation['medium'] if risk_level > self.risk_thresholds['medium'] else
            self.risk_mitigation['low']
        )
        for action_idx, action_name in self.action_map.items():
            action_probs[action_idx] *= mitigation[action_name]
        action_probs = action_probs / action_probs.sum()
        action = torch.multinomial(action_probs, 1).item()
        confidence = action_probs[action].item()
        
        self.state_history.append(state_tensor)
        self.action_history.append(action)
        
        return {
            'action': self.action_map[action],
            'confidence': confidence,
            'risk_level': risk_level,
            'timestamp': current_time,
        }
    
    def make_decision(self, current_state, objects, lanes, signs, predictions):
        """
        Generate a driving decision based on the current state and predictions.

        Args:
            current_state (dict): Current vehicle state
            objects (list): Detected objects
            lanes (list): Detected lanes
            signs (list): Detected traffic signs
            predictions (dict): AISAR predictions
            
        Returns:
            dict: Driving decision with action, confidence, and explanation
        """
        # Calculate risk factors based on objects, lanes, and signs
        risk_factors = self._calculate_risk_factors(objects, lanes, signs, predictions)
        
        # Update with calculated risk factors instead of a fixed value
        decision = self.update(current_state, predictions, {'overall_risk': risk_factors['overall_risk']})
        
        # Add explanation for the decision
        explanation = f"Action: {decision['action']}, Risk level: {decision['risk_level']}."
        
        # Include the explanation and risk factors in the return dictionary
        return {
            'action': decision['action'],
            'confidence': decision['confidence'],
            'risk_level': decision['risk_level'],
            'explanation': explanation,
            'risks': risk_factors  # Add risk factors for driver analytics
        }
    
    def _calculate_risk_factors(self, objects, lanes, signs, predictions):
        """
        Calculate risk factors based on detected objects, lanes, and signs.
        
        Args:
            objects (list): Detected objects
            lanes (list): Detected lanes
            signs (list): Detected traffic signs
            predictions (dict): AISAR predictions
            
        Returns:
            dict: Risk factors
        """
        # Initialize risk factors
        risk_factors = {
            'overall_risk': 0.0,
            'collision_risk': 0.0,
            'lane_deviation_risk': 0.0,
            'speed_risk': 0.0,
            'sign_violation_risk': 0.0
        }
        
        # Calculate collision risk based on nearby objects
        if objects:
            # Find closest object
            min_distance = float('inf')
            for obj in objects:
                if 'distance' in obj and obj['distance'] < min_distance:
                    min_distance = obj['distance']
            
            # Higher risk for closer objects
            if min_distance < 50:
                risk_factors['collision_risk'] = 0.9
            elif min_distance < 100:
                risk_factors['collision_risk'] = 0.6
            elif min_distance < 200:
                risk_factors['collision_risk'] = 0.3
            else:
                risk_factors['collision_risk'] = 0.1
        
        # Calculate lane deviation risk
        if lanes:
            max_deviation = 0.0
            for lane in lanes:
                if 'deviation' in lane and abs(lane['deviation']) > max_deviation:
                    max_deviation = abs(lane['deviation'])
            
            # Higher risk for larger deviations
            if max_deviation > 0.5:
                risk_factors['lane_deviation_risk'] = 0.8
            elif max_deviation > 0.3:
                risk_factors['lane_deviation_risk'] = 0.5
            elif max_deviation > 0.1:
                risk_factors['lane_deviation_risk'] = 0.2
            else:
                risk_factors['lane_deviation_risk'] = 0.0
        
        # Calculate sign violation risk
        if signs:
            for sign in signs:
                if sign.get('type') in ['stop', 'yield', 'speed_limit']:
                    risk_factors['sign_violation_risk'] = 0.7
                    break
        
        # Use AISAR predictions for speed risk if available
        if predictions and 'collision_risks' in predictions:
            collision_risks = predictions['collision_risks']
            if collision_risks:
                max_risk = max([risk.get('risk_level', 0) for risk in collision_risks], default=0)
                risk_factors['speed_risk'] = max_risk
        
        # Calculate overall risk as weighted average
        risk_factors['overall_risk'] = (
            0.4 * risk_factors['collision_risk'] +
            0.3 * risk_factors['lane_deviation_risk'] +
            0.2 * risk_factors['speed_risk'] +
            0.1 * risk_factors['sign_violation_risk']
        )
        
        return risk_factors


    def reset(self):
        self.state_history.clear()
        self.action_history.clear()
        self.reward_history.clear()
        self.last_update_time = None
        self.last_performance = 0.0
