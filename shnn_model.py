import numpy as np
import random
import time
from collections import deque

class SHNNModel:
    """
    Self-Healing Neural Network (SHNN) Model.
    Makes real-time driving decisions based on vehicle state, detected objects, lane data, and traffic signs.
    Features self-healing capabilities to recover from errors and adapt to changing conditions.
    """
    
    def __init__(self, learning_rate=0.01, error_threshold=0.2):
        """
        Initialize the SHNN model.
        
        Args:
            learning_rate (float): Rate at which the model learns from mistakes
            error_threshold (float): Threshold for activating self-healing mechanisms
        """
        self.learning_rate = learning_rate
        self.error_threshold = error_threshold
        
        # Decision weights (simple implementation)
        self.weights = {
            'proximity': 0.4,     # Weight for object proximity
            'trajectory': 0.3,    # Weight for predicted trajectories
            'lane_deviation': 0.2, # Weight for lane position
            'sign_compliance': 0.1  # Weight for traffic sign compliance
        }
        
        # History of decisions and their outcomes
        self.decision_history = deque(maxlen=100)
        
        # Error tracking
        self.error_count = 0
        self.last_error_time = None
        
        # Decision state
        self.current_decision = 'maintain'  # Default decision
        self.decision_confidence = 1.0
        self.decision_explanation = None
        
        # Driver analytics
        self.driver_profile = {
            'risk_tolerance': 0.5,  # 0.0 = very cautious, 1.0 = very risky
            'reaction_time': 0.5,   # Estimated reaction time in seconds
            'attention_score': 1.0,  # Attention level (0.0-1.0)
            'compliance_score': 1.0  # Compliance with traffic rules (0.0-1.0)
        }
        
        # Risk management
        self.risk_factors = {
            'collision_risk': 0.0,
            'lane_deviation_risk': 0.0,
            'speed_risk': 0.0,
            'sign_violation_risk': 0.0,
            'overall_risk': 0.0
        }
        
        # Possible decisions
        self.decisions = [
            'maintain',  # Maintain current speed and direction
            'accelerate', # Accelerate
            'decelerate', # Slow down
            'stop',      # Come to a stop
            'lane_left', # Move left within lane
            'lane_right' # Move right within lane
        ]
    
    def make_decision(self, vehicle_state, objects, lanes, signs, predictions):
        """
        Make a driving decision based on current state and predictions.
        
        Args:
            vehicle_state (dict): Current state of the vehicle
            objects (list): Detected objects
            lanes (list): Detected lane markings
            signs (list): Detected traffic signs
            predictions (dict): Future state predictions from AISAR model
            
        Returns:
            dict: Decision data including action, confidence, and explanation
        """
        # Calculate risk scores for each factor
        self._assess_risks(vehicle_state, objects, lanes, signs, predictions)
        
        # Calculate decision scores
        decision_scores = {}
        for decision in self.decisions:
            decision_scores[decision] = self._calculate_decision_score(decision, vehicle_state, predictions)
        
        # Select the best decision
        best_decision = max(decision_scores, key=decision_scores.get)
        confidence = decision_scores[best_decision]
        
        # Record the decision
        self.current_decision = best_decision
        self.decision_confidence = confidence
        self.decision_explanation = self._generate_explanation(best_decision, decision_scores)
        
        # Update driver analytics based on decisions and risks
        self._update_driver_analytics(vehicle_state, signs)
        
        # Check for errors and self-heal if necessary
        self._check_for_errors(vehicle_state, objects, lanes, signs)
        
        # Add to decision history
        self.decision_history.append({
            'decision': best_decision,
            'confidence': confidence,
            'timestamp': time.time(),
            'risks': self.risk_factors.copy()
        })
        
        return {
            'action': best_decision,
            'confidence': confidence,
            'explanation': self.decision_explanation,
            'risks': self.risk_factors,
            'driver_analytics': self.driver_profile
        }
    
    def _assess_risks(self, vehicle_state, objects, lanes, signs, predictions):
        """
        Assess risks based on current state and predictions.
        
        Args:
            vehicle_state (dict): Current state of the vehicle
            objects (list): Detected objects
            lanes (list): Detected lane markings
            signs (list): Detected traffic signs
            predictions (dict): Future state predictions from AISAR model
        """
        # Assess collision risk
        collision_risk = 0.0
        if 'collision_risks' in predictions:
            collision_risk = min(1.0, max(0.0, predictions['collision_risks'] / 10.0))
        self.risk_factors['collision_risk'] = collision_risk
        
        # Assess lane deviation risk
        lane_deviation_risk = 0.0
        if lanes and 'position' in vehicle_state:
            # Calculate distance from lane center
            lane_center = lanes[0].get('center_x', 0) if lanes else 0
            vehicle_position = vehicle_state.get('position', (0, 0))[0]
            lane_width = lanes[0].get('width', 100) if lanes else 100
            
            # Normalize distance as a percentage of lane width
            distance_from_center = abs(vehicle_position - lane_center)
            lane_deviation_risk = min(1.0, (distance_from_center / (lane_width * 0.5)) ** 2)
        self.risk_factors['lane_deviation_risk'] = lane_deviation_risk
        
        # Assess speed risk
        speed_risk = 0.0
        if 'speed' in vehicle_state:
            # Check for speed limit signs
            speed_limit = 65  # Default
            for sign in signs:
                if sign.get('type') == 'speed_limit' and sign.get('value'):
                    try:
                        speed_limit = int(sign['value'])
                        break
                    except (ValueError, TypeError):
                        pass
            
            # Calculate risk based on speed vs limit
            vehicle_speed = vehicle_state.get('speed', 0)
            if vehicle_speed > speed_limit:
                speed_risk = min(1.0, (vehicle_speed - speed_limit) / 20.0)  # 20 mph over = max risk
        self.risk_factors['speed_risk'] = speed_risk
        
        # Assess sign violation risk
        sign_violation_risk = 0.0
        for sign in signs:
            sign_type = sign.get('type', '')
            # Check for stop sign compliance
            if sign_type == 'stop' and vehicle_state.get('speed', 0) > 5:  # Not stopping
                sign_violation_risk = max(sign_violation_risk, 0.8)
            # Check for yield sign compliance
            elif sign_type == 'yield' and self.risk_factors['collision_risk'] > 0.3:
                sign_violation_risk = max(sign_violation_risk, 0.6)
        self.risk_factors['sign_violation_risk'] = sign_violation_risk
        
        # Calculate overall risk (weighted average)
        self.risk_factors['overall_risk'] = (
            0.4 * collision_risk +
            0.3 * lane_deviation_risk +
            0.2 * speed_risk +
            0.1 * sign_violation_risk
        )
    
    def _calculate_decision_score(self, decision, vehicle_state, predictions):
        """
        Calculate a score for a potential decision.
        
        Args:
            decision (str): Potential decision to evaluate
            vehicle_state (dict): Current state of the vehicle
            predictions (dict): Future state predictions from AISAR model
            
        Returns:
            float: Score for the decision (higher is better)
        """
        # Base score
        score = 0.5
        
        # Adjust score based on current risks and decision type
        if decision == 'maintain':
            # Maintaining is good if risks are low
            score += (1.0 - self.risk_factors['overall_risk']) * 0.5
        
        elif decision == 'accelerate':
            # Acceleration is good if collision risk is low and we're under speed limit
            score += (1.0 - self.risk_factors['collision_risk']) * 0.3
            score -= self.risk_factors['speed_risk'] * 0.7  # Penalty for speeding
        
        elif decision == 'decelerate':
            # Deceleration is good if collision risk or speed risk is high
            score += self.risk_factors['collision_risk'] * 0.4
            score += self.risk_factors['speed_risk'] * 0.3
        
        elif decision == 'stop':
            # Stopping is good if collision risk is very high or at stop signs
            score += max(0, self.risk_factors['collision_risk'] - 0.7) * 2.0
            score += self.risk_factors['sign_violation_risk'] * 0.8
        
        elif decision == 'lane_left' or decision == 'lane_right':
            # Lane positioning is good to reduce lane deviation
            if self.risk_factors['lane_deviation_risk'] > 0.2:
                score += 0.3
            
            # Check if this movement helps avoid collisions
            predicted_collisions = predictions.get('collision_risks', [])
            if predicted_collisions:
                # If moving this way reduces collision risk, increase score
                if (decision == 'lane_left' and any(c.get('position', (0, 0))[0] > vehicle_state.get('position', (0, 0))[0] for c in predicted_collisions)) or \
                   (decision == 'lane_right' and any(c.get('position', (0, 0))[0] < vehicle_state.get('position', (0, 0))[0] for c in predicted_collisions)):
                    score += 0.4
        
        # Apply driver profile adjustments
        score = self._adjust_for_driver_profile(decision, score)
        
        # Normalize score to 0.0-1.0 range
        return max(0.0, min(1.0, score))
    
    def _adjust_for_driver_profile(self, decision, score):
        """
        Adjust decision score based on driver profile.
        
        Args:
            decision (str): Decision being evaluated
            score (float): Initial score
            
        Returns:
            float: Adjusted score
        """
        # Adjust based on risk tolerance
        if decision in ['accelerate', 'maintain'] and self.driver_profile['risk_tolerance'] < 0.3:
            score -= 0.1  # Cautious drivers prefer slower speeds
        elif decision in ['decelerate', 'stop'] and self.driver_profile['risk_tolerance'] > 0.7:
            score -= 0.1  # Risk-tolerant drivers prefer maintaining speed
        
        # Adjust based on attention score
        if self.driver_profile['attention_score'] < 0.5:
            # Lower attention means more conservative decisions
            if decision in ['accelerate']:
                score -= 0.2
            elif decision in ['decelerate', 'stop']:
                score += 0.1
        
        # Adjust based on compliance score
        if self.driver_profile['compliance_score'] < 0.7:
            # Lower compliance means less regard for traffic rules
            if decision == 'stop' and self.risk_factors['sign_violation_risk'] > 0:
                score -= 0.15  # Less inclined to stop at signs
        
        return score
    
    def _generate_explanation(self, decision, decision_scores):
        """
        Generate a human-readable explanation for a decision.
        
        Args:
            decision (str): Selected decision
            decision_scores (dict): Scores for each decision option
            
        Returns:
            str: Explanation text
        """
        explanation = f"Decision: {decision.upper()} (confidence: {decision_scores[decision]:.2f})\n"
        
        # Add risk factor information
        explanation += f"Risk factors: collision ({self.risk_factors['collision_risk']:.2f}), "
        explanation += f"lane deviation ({self.risk_factors['lane_deviation_risk']:.2f}), "
        explanation += f"speed ({self.risk_factors['speed_risk']:.2f}), "
        explanation += f"sign violation ({self.risk_factors['sign_violation_risk']:.2f})\n"
        
        # Add specific reason for the decision
        if decision == 'maintain':
            explanation += "Maintaining current speed and direction is safe."
        elif decision == 'accelerate':
            explanation += "Accelerating is optimal based on current conditions."
        elif decision == 'decelerate':
            if self.risk_factors['collision_risk'] > 0.3:
                explanation += "Slowing down to reduce collision risk."
            elif self.risk_factors['speed_risk'] > 0.3:
                explanation += "Slowing down to comply with speed limit."
            else:
                explanation += "Slowing down for safer operation."
        elif decision == 'stop':
            if self.risk_factors['collision_risk'] > 0.7:
                explanation += "Stopping to avoid imminent collision."
            elif self.risk_factors['sign_violation_risk'] > 0.5:
                explanation += "Stopping to comply with traffic sign."
            else:
                explanation += "Stopping for safety reasons."
        elif decision == 'lane_left':
            explanation += "Moving left within lane for better positioning."
        elif decision == 'lane_right':
            explanation += "Moving right within lane for better positioning."
        
        return explanation
    
    def _update_driver_analytics(self, vehicle_state, signs):
        """
        Update driver analytics based on behavior patterns.
        
        Args:
            vehicle_state (dict): Current state of the vehicle
            signs (list): Detected traffic signs
        """
        # Update risk tolerance based on speed relative to conditions
        if 'speed' in vehicle_state and self.risk_factors['overall_risk'] > 0.4:
            # Adjust risk tolerance if driving fast in risky conditions
            risk_speed_ratio = vehicle_state['speed'] * self.risk_factors['overall_risk'] / 100.0
            if risk_speed_ratio > 0.7:
                self.driver_profile['risk_tolerance'] = min(1.0, self.driver_profile['risk_tolerance'] + 0.01)
            elif risk_speed_ratio < 0.3:
                self.driver_profile['risk_tolerance'] = max(0.0, self.driver_profile['risk_tolerance'] - 0.01)
        
        # Update compliance score based on sign violations
        if self.risk_factors['sign_violation_risk'] > 0.5:
            self.driver_profile['compliance_score'] = max(0.0, self.driver_profile['compliance_score'] - 0.05)
        else:
            self.driver_profile['compliance_score'] = min(1.0, self.driver_profile['compliance_score'] + 0.01)
        
        # Update attention score based on lane deviation
        if self.risk_factors['lane_deviation_risk'] > 0.7:
            self.driver_profile['attention_score'] = max(0.0, self.driver_profile['attention_score'] - 0.05)
        else:
            self.driver_profile['attention_score'] = min(1.0, self.driver_profile['attention_score'] + 0.01)
    
    def _check_for_errors(self, vehicle_state, objects, lanes, signs):
        """
        Check for potential errors and trigger self-healing if needed.
        
        Args:
            vehicle_state (dict): Current state of the vehicle
            objects (list): Detected objects
            lanes (list): Detected lane markings
            signs (list): Detected traffic signs
        """
        error_detected = False
        
        # Check for inconsistent decisions
        if len(self.decision_history) >= 3:
            recent_decisions = [d['decision'] for d in list(self.decision_history)[-3:]]
            if len(set(recent_decisions)) == 3:  # All 3 recent decisions are different
                if recent_decisions[-1] != 'maintain':  # Not just returning to normal
                    error_detected = True
                    self.error_count += 1
        
        # Check for critical risk with inappropriate decision
        if self.risk_factors['overall_risk'] > 0.8 and self.current_decision not in ['decelerate', 'stop']:
            error_detected = True
            self.error_count += 1
        
        # Check for very low confidence decisions
        if self.decision_confidence < 0.3:
            error_detected = True
            self.error_count += 1
        
        # If error detected and above threshold, trigger self-healing
        current_time = time.time()
        if error_detected:
            if self.last_error_time is None or (current_time - self.last_error_time) > 10.0:
                self.error_count = 1  # Reset if errors are spread out
            
            self.last_error_time = current_time
            
            if self.error_count >= 3:
                self._self_heal()
                self.error_count = 0
    
    def _self_heal(self):
        """
        Implement self-healing mechanisms to recover from errors.
        """
        # Recalibrate weights
        self.weights = {
            'proximity': 0.4 + random.uniform(-0.1, 0.1),
            'trajectory': 0.3 + random.uniform(-0.1, 0.1),
            'lane_deviation': 0.2 + random.uniform(-0.1, 0.1),
            'sign_compliance': 0.1 + random.uniform(-0.05, 0.05)
        }
        
        # Normalize weights
        total = sum(self.weights.values())
        self.weights = {k: v/total for k, v in self.weights.items()}
        
        # Reset confidence
        self.decision_confidence = 0.5
        
        # Default to safe decision
        self.current_decision = 'maintain'
        
        # Log self-healing event
        print(f"[SHNN] Self-healing triggered at {time.time()}")
        print(f"[SHNN] New weights: {self.weights}")
    
    def get_driver_analytics(self):
        """
        Get the current driver analytics.
        
        Returns:
            dict: Driver analytics data
        """
        return self.driver_profile
    
    def get_risk_management(self):
        """
        Get the current risk management factors.
        
        Returns:
            dict: Risk management data
        """
        return self.risk_factors
    
    def get_decision_history(self):
        """
        Get the decision history.
        
        Returns:
            list: Recent driving decisions
        """
        return list(self.decision_history)