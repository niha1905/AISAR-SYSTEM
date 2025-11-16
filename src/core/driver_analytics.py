import numpy as np
import time
from collections import deque

class DriverAnalytics:
    """
    Analyzes driver behavior, provides recommendations, and tracks risk patterns.
    Uses data from the SHNN and AISAR models to generate insights.
    """
    
    def __init__(self, history_length=1000):
        """
        Initialize the driver analytics system.
        
        Args:
            history_length (int): Maximum number of records to keep in history
        """
        self.history_length = history_length
        
        # Record history
        self.risk_history = deque(maxlen=history_length)
        self.decision_history = deque(maxlen=history_length)
        self.driver_profile_history = deque(maxlen=history_length)
        
        # Analysis results
        self.behavior_patterns = {
            'aggressive_acceleration': 0.0,
            'hard_braking': 0.0,
            'lane_discipline': 0.0,
            'rule_compliance': 0.0,
            'risk_taking': 0.0,
            'distraction_level': 0.0
        }
        
        # Safety score components (0-100 scale)
        self.safety_scores = {
            'overall_safety': 100.0,
            'collision_avoidance': 100.0,
            'speed_management': 100.0,
            'lane_keeping': 100.0,
            'sign_compliance': 100.0,
            'attention': 100.0
        }
        
        # Recommendations
        self.recommendations = []
        
        # Last update time
        self.last_update_time = None
    
    def update(self, shnn_decision, aisar_risk, vehicle_state, timestamp=None):
        """
        Update analytics with new data from a single frame.
        
        Args:
            shnn_decision (dict): Decision data from SHNN model
            aisar_risk (dict): Risk data from AISAR model
            vehicle_state (dict): Current vehicle state
            timestamp (float): Timestamp or None to use current time
        """
        if timestamp is None:
            timestamp = time.time()
        
        # Extract key metrics
        risk_factors = shnn_decision.get('risks', {})
        action = shnn_decision.get('action', 'maintain')
        driver_profile = shnn_decision.get('driver_analytics', {})
        
        # If risk_factors is empty, create default values to ensure recommendations work
        if not risk_factors:
            risk_factors = {
                'overall_risk': shnn_decision.get('risk_level', 0.5),
                'collision_risk': 0.3,
                'lane_deviation_risk': 0.2,
                'speed_risk': 0.3,
                'sign_violation_risk': 0.1
            }
        
        # Create records
        risk_record = {
            'timestamp': timestamp,
            'overall_risk': risk_factors.get('overall_risk', 0.0),
            'collision_risk': risk_factors.get('collision_risk', 0.0),
            'lane_deviation_risk': risk_factors.get('lane_deviation_risk', 0.0),
            'speed_risk': risk_factors.get('speed_risk', 0.0),
            'sign_violation_risk': risk_factors.get('sign_violation_risk', 0.0),
            'aisar_risk': aisar_risk
        }
        
        decision_record = {
            'timestamp': timestamp,
            'action': action,
            'confidence': shnn_decision.get('confidence', 1.0),
            'explanation': shnn_decision.get('explanation', '')
        }
        
        driver_profile_record = {
            'timestamp': timestamp,
            'risk_tolerance': driver_profile.get('risk_tolerance', 0.5),
            'reaction_time': driver_profile.get('reaction_time', 0.5),
            'attention_score': driver_profile.get('attention_score', 1.0),
            'compliance_score': driver_profile.get('compliance_score', 1.0)
        }
        
        # Add to history
        self.risk_history.append(risk_record)
        self.decision_history.append(decision_record)
        self.driver_profile_history.append(driver_profile_record)
        
        # Calculate time difference and update patterns
        if self.last_update_time is not None:
            time_diff = timestamp - self.last_update_time
            # Update behavior patterns
            self._update_behavior_patterns(action, risk_factors, driver_profile, vehicle_state, time_diff)
        else:
            # First update - use default time diff
            time_diff = 0.033  # Assume ~30fps
            # Initialize behavior patterns with some values to generate initial recommendations
            self._update_behavior_patterns(action, risk_factors, driver_profile, vehicle_state, time_diff)
        
        # Always update safety scores and generate recommendations
        self._update_safety_scores(risk_record, decision_record, driver_profile_record)
        self._generate_recommendations()
        
        self.last_update_time = timestamp
    
    def _update_behavior_patterns(self, action, risk_factors, driver_profile, vehicle_state, time_diff):
        """
        Update behavior pattern analysis.
        
        Args:
            action (str): Current driving action
            risk_factors (dict): Current risk factors
            driver_profile (dict): Current driver profile
            vehicle_state (dict): Current vehicle state
            time_diff (float): Time since last update in seconds
        """
        # Factor for how quickly patterns change (smaller = slower changes)
        # For a typical update rate of 30fps, this means patterns update over ~3 seconds
        change_factor = min(1.0, time_diff * 0.01)
        
        # Update aggressive acceleration pattern
        if action == 'accelerate' and risk_factors.get('overall_risk', 0.0) > 0.4:
            # Acceleration in risky situations is aggressive
            self.behavior_patterns['aggressive_acceleration'] += change_factor * 0.3
        else:
            self.behavior_patterns['aggressive_acceleration'] -= change_factor * 0.1
        
        # Update hard braking pattern
        if action in ['decelerate', 'stop'] and vehicle_state.get('speed', 0) > 30:
            # Quick deceleration from high speed is hard braking
            self.behavior_patterns['hard_braking'] += change_factor * 0.3
        else:
            self.behavior_patterns['hard_braking'] -= change_factor * 0.1
        
        # Update lane discipline pattern
        lane_deviation = risk_factors.get('lane_deviation_risk', 0.0)
        if lane_deviation > 0.5:
            self.behavior_patterns['lane_discipline'] -= change_factor * 0.3
        else:
            self.behavior_patterns['lane_discipline'] += change_factor * 0.1
        
        # Update rule compliance pattern
        sign_violation = risk_factors.get('sign_violation_risk', 0.0)
        speed_risk = risk_factors.get('speed_risk', 0.0)
        if sign_violation > 0.5 or speed_risk > 0.5:
            self.behavior_patterns['rule_compliance'] -= change_factor * 0.3
        else:
            self.behavior_patterns['rule_compliance'] += change_factor * 0.1
        
        # Update risk taking pattern
        risk_taking = driver_profile.get('risk_tolerance', 0.5)
        self.behavior_patterns['risk_taking'] = 0.8 * self.behavior_patterns['risk_taking'] + 0.2 * risk_taking
        
        # Update distraction level pattern
        attention = driver_profile.get('attention_score', 1.0)
        self.behavior_patterns['distraction_level'] = 0.8 * self.behavior_patterns['distraction_level'] + 0.2 * (1.0 - attention)
        
        # Ensure all patterns are within 0-1 range
        for key in self.behavior_patterns:
            self.behavior_patterns[key] = max(0.0, min(1.0, self.behavior_patterns[key]))
    
    def _update_safety_scores(self, risk_record, decision_record, driver_profile_record):
        """
        Update safety scores based on recent data.
        
        Args:
            risk_record (dict): Current risk record
            decision_record (dict): Current decision record
            driver_profile_record (dict): Current driver profile record
        """
        # Calculate collision avoidance score (100 = perfect, 0 = dangerous)
        collision_score = 100 - (risk_record['collision_risk'] * 100)
        self.safety_scores['collision_avoidance'] = 0.95 * self.safety_scores['collision_avoidance'] + 0.05 * collision_score
        
        # Calculate speed management score
        speed_score = 100 - (risk_record['speed_risk'] * 100)
        self.safety_scores['speed_management'] = 0.95 * self.safety_scores['speed_management'] + 0.05 * speed_score
        
        # Calculate lane keeping score
        lane_score = 100 - (risk_record['lane_deviation_risk'] * 100)
        self.safety_scores['lane_keeping'] = 0.95 * self.safety_scores['lane_keeping'] + 0.05 * lane_score
        
        # Calculate sign compliance score
        sign_score = 100 - (risk_record['sign_violation_risk'] * 100)
        self.safety_scores['sign_compliance'] = 0.95 * self.safety_scores['sign_compliance'] + 0.05 * sign_score
        
        # Calculate attention score
        attention_score = driver_profile_record['attention_score'] * 100
        self.safety_scores['attention'] = 0.95 * self.safety_scores['attention'] + 0.05 * attention_score
        
        # Calculate overall safety score (weighted average)
        self.safety_scores['overall_safety'] = (
            0.3 * self.safety_scores['collision_avoidance'] +
            0.2 * self.safety_scores['speed_management'] +
            0.2 * self.safety_scores['lane_keeping'] +
            0.15 * self.safety_scores['sign_compliance'] +
            0.15 * self.safety_scores['attention']
        )
        
        # Ensure all scores are within 0-100 range
        for key in self.safety_scores:
            self.safety_scores[key] = max(0.0, min(100.0, self.safety_scores[key]))
    
    def _generate_recommendations(self):
        """
        Generate personalized recommendations based on observed patterns.
        Uses adaptive messaging based on severity and maintains a history
        of previously shown recommendations to avoid repetition.
        """
        # Store current recommendations before generating new ones
        previous_recommendations = self.recommendations.copy() if hasattr(self, 'recommendations') else []
        self.recommendations = []
        
        # Track recommendation IDs to avoid duplicates
        recommendation_ids = set()
        
        # Safety recommendations based on low scores with adaptive messaging
        self._add_safety_recommendation(
            'collision_avoidance', 
            recommendation_ids,
            {
                'severe': {'threshold': 50, 'priority': 'high', 'message': 'URGENT: Increase following distance immediately - collision risk is high'},
                'moderate': {'threshold': 70, 'priority': 'high', 'message': 'Maintain greater following distance from other vehicles'},
                'mild': {'threshold': 85, 'priority': 'medium', 'message': 'Consider increasing your following distance for better safety margin'}
            }
        )
        
        self._add_safety_recommendation(
            'speed_management', 
            recommendation_ids,
            {
                'severe': {'threshold': 50, 'priority': 'high', 'message': 'URGENT: Reduce speed now - current speed is unsafe for conditions'},
                'moderate': {'threshold': 70, 'priority': 'high', 'message': 'Reduce speed, especially in areas with traffic or poor visibility'},
                'mild': {'threshold': 85, 'priority': 'medium', 'message': 'Monitor your speed more carefully in changing conditions'}
            }
        )
        
        self._add_safety_recommendation(
            'lane_keeping', 
            recommendation_ids,
            {
                'severe': {'threshold': 50, 'priority': 'high', 'message': 'URGENT: Correct lane position - you are drifting dangerously'},
                'moderate': {'threshold': 70, 'priority': 'medium', 'message': 'Improve lane discipline and avoid drifting between lanes'},
                'mild': {'threshold': 85, 'priority': 'medium', 'message': 'Pay more attention to maintaining consistent lane position'}
            }
        )
        
        self._add_safety_recommendation(
            'sign_compliance', 
            recommendation_ids,
            {
                'severe': {'threshold': 50, 'priority': 'high', 'message': 'URGENT: Obey traffic signs and signals - critical violations detected'},
                'moderate': {'threshold': 70, 'priority': 'high', 'message': 'Adhere to traffic signs and signals more consistently'},
                'mild': {'threshold': 85, 'priority': 'medium', 'message': 'Be more attentive to traffic signs in your surroundings'}
            }
        )
        
        self._add_safety_recommendation(
            'attention', 
            recommendation_ids,
            {
                'severe': {'threshold': 50, 'priority': 'high', 'message': 'URGENT: Focus on driving - dangerous distraction level detected'},
                'moderate': {'threshold': 70, 'priority': 'high', 'message': 'Increase focus on the road and reduce distractions'},
                'mild': {'threshold': 85, 'priority': 'medium', 'message': 'Minimize potential distractions to improve driving focus'}
            }
        )
        
        # Behavior-based recommendations with adaptive messaging
        self._add_behavior_recommendation(
            'aggressive_acceleration', 
            recommendation_ids,
            {
                'severe': {'threshold': 0.8, 'priority': 'high', 'message': 'Aggressive acceleration detected - ease off the accelerator'},
                'moderate': {'threshold': 0.7, 'priority': 'medium', 'message': 'Practice smoother, more gradual acceleration'},
                'mild': {'threshold': 0.6, 'priority': 'low', 'message': 'Consider gentler acceleration for improved efficiency'}
            }
        )
        
        self._add_behavior_recommendation(
            'hard_braking', 
            recommendation_ids,
            {
                'severe': {'threshold': 0.8, 'priority': 'high', 'message': 'Frequent hard braking detected - increase following distance'},
                'moderate': {'threshold': 0.7, 'priority': 'medium', 'message': 'Anticipate stops earlier to avoid hard braking'},
                'mild': {'threshold': 0.6, 'priority': 'low', 'message': 'Smoother braking improves comfort and reduces vehicle wear'}
            }
        )
        
        self._add_behavior_recommendation(
            'risk_taking', 
            recommendation_ids,
            {
                'severe': {'threshold': 0.8, 'priority': 'high', 'message': 'High-risk driving detected - reduce risky maneuvers immediately'},
                'moderate': {'threshold': 0.7, 'priority': 'high', 'message': 'Adopt a more cautious approach, especially in complex traffic'},
                'mild': {'threshold': 0.6, 'priority': 'medium', 'message': 'Consider a more defensive driving style for better safety'}
            }
        )
        
        self._add_behavior_recommendation(
            'distraction_level', 
            recommendation_ids,
            {
                'severe': {'threshold': 0.8, 'priority': 'high', 'message': 'Critical distraction level - refocus on driving immediately'},
                'moderate': {'threshold': 0.6, 'priority': 'high', 'message': 'Minimize distractions and maintain focus on driving'},
                'mild': {'threshold': 0.4, 'priority': 'medium', 'message': 'Stay alert and avoid potential distractions while driving'}
            }
        )
        
        # Add contextual recommendations based on recent history
        self._add_contextual_recommendations(recommendation_ids)
        
        # Prioritize recommendations
        self.recommendations = sorted(
            self.recommendations, 
            key=lambda x: (
                0 if x['priority'] == 'high' else 
                1 if x['priority'] == 'medium' else 2,
                # Secondary sort by whether it's a new recommendation
                0 if not any(prev['message'] == x['message'] for prev in previous_recommendations) else 1
            )
        )
        
        # Limit to top 3 recommendations
        self.recommendations = self.recommendations[:3]
    
    def _add_safety_recommendation(self, score_key, recommendation_ids, messages):
        """
        Add a safety recommendation based on score severity.
        
        Args:
            score_key (str): The safety score key to check
            recommendation_ids (set): Set of existing recommendation IDs to avoid duplicates
            messages (dict): Dictionary of severity levels with thresholds and messages
        """
        score = self.safety_scores[score_key]
        
        # Generate a unique ID for this recommendation type
        rec_id = f"safety_{score_key}"
        
        # Check if we already added a recommendation of this type
        if rec_id in recommendation_ids:
            return
            
        # Add recommendation based on severity
        if score < messages['severe']['threshold']:
            self.recommendations.append({
                'id': rec_id,
                'type': 'safety',
                'priority': messages['severe']['priority'],
                'message': messages['severe']['message'],
                'score': score
            })
            recommendation_ids.add(rec_id)
        elif score < messages['moderate']['threshold']:
            self.recommendations.append({
                'id': rec_id,
                'type': 'safety',
                'priority': messages['moderate']['priority'],
                'message': messages['moderate']['message'],
                'score': score
            })
            recommendation_ids.add(rec_id)
        elif score < messages['mild']['threshold']:
            self.recommendations.append({
                'id': rec_id,
                'type': 'safety',
                'priority': messages['mild']['priority'],
                'message': messages['mild']['message'],
                'score': score
            })
            recommendation_ids.add(rec_id)
    
    def _add_behavior_recommendation(self, pattern_key, recommendation_ids, messages):
        """
        Add a behavior recommendation based on pattern severity.
        
        Args:
            pattern_key (str): The behavior pattern key to check
            recommendation_ids (set): Set of existing recommendation IDs to avoid duplicates
            messages (dict): Dictionary of severity levels with thresholds and messages
        """
        pattern_value = self.behavior_patterns[pattern_key]
        
        # Generate a unique ID for this recommendation type
        rec_id = f"behavior_{pattern_key}"
        
        # Check if we already added a recommendation of this type
        if rec_id in recommendation_ids:
            return
            
        # Add recommendation based on severity
        if pattern_value > messages['severe']['threshold']:
            self.recommendations.append({
                'id': rec_id,
                'type': 'behavior',
                'priority': messages['severe']['priority'],
                'message': messages['severe']['message'],
                'score': pattern_value
            })
            recommendation_ids.add(rec_id)
        elif pattern_value > messages['moderate']['threshold']:
            self.recommendations.append({
                'id': rec_id,
                'type': 'behavior',
                'priority': messages['moderate']['priority'],
                'message': messages['moderate']['message'],
                'score': pattern_value
            })
            recommendation_ids.add(rec_id)
        elif pattern_value > messages['mild']['threshold']:
            self.recommendations.append({
                'id': rec_id,
                'type': 'behavior',
                'priority': messages['mild']['priority'],
                'message': messages['mild']['message'],
                'score': pattern_value
            })
            recommendation_ids.add(rec_id)
    
    def _add_contextual_recommendations(self, recommendation_ids):
        """
        Add contextual recommendations based on patterns in driving history.
        
        Args:
            recommendation_ids (set): Set of existing recommendation IDs to avoid duplicates
        """
        # Skip if we don't have enough history
        if len(self.decision_history) < 10:
            return
            
        # Check for frequent hard braking followed by acceleration (stop-and-go pattern)
        stop_go_pattern = False
        for i in range(len(self.decision_history) - 1):
            if (self.decision_history[i]['action'] == 'stop' or 
                self.decision_history[i]['action'] == 'decelerate') and \
               self.decision_history[i+1]['action'] == 'accelerate':
                stop_go_pattern = True
                break
                
        if stop_go_pattern and 'pattern_stop_go' not in recommendation_ids:
            self.recommendations.append({
                'id': 'pattern_stop_go',
                'type': 'pattern',
                'priority': 'medium',
                'message': 'Try to maintain more consistent speed to avoid stop-and-go driving',
                'score': 0.7
            })
            recommendation_ids.add('pattern_stop_go')
            
        # Check for frequent lane changes
        lane_changes = 0
        for i in range(min(20, len(self.risk_history))):
            if self.risk_history[i]['lane_deviation_risk'] > 0.7:
                lane_changes += 1
                
        if lane_changes >= 3 and 'pattern_lane_changes' not in recommendation_ids:
            self.recommendations.append({
                'id': 'pattern_lane_changes',
                'type': 'pattern',
                'priority': 'medium',
                'message': 'Frequent lane changes detected - try to plan your route better',
                'score': 0.7
            })
            recommendation_ids.add('pattern_lane_changes')
    
    def get_analytics_summary(self):
        """
        Get a summary of driver analytics.
        
        Returns:
            dict: Summary of analytics data
        """
        return {
            'safety_scores': self.safety_scores,
            'behavior_patterns': self.behavior_patterns,
            'recommendations': self.recommendations,
            'history_stats': self._calculate_history_stats()
        }
    
    def _calculate_history_stats(self):
        """
        Calculate statistics from history data.
        
        Returns:
            dict: Statistical summary
        """
        if not self.risk_history:
            return {}
        
        # Get last hour of data
        current_time = time.time()
        hour_ago = current_time - 3600
        
        recent_risks = [r for r in self.risk_history if r['timestamp'] > hour_ago]
        recent_decisions = [d for d in self.decision_history if d['timestamp'] > hour_ago]
        
        if not recent_risks or not recent_decisions:
            return {}
        
        # Calculate average risks
        avg_overall_risk = sum(r['overall_risk'] for r in recent_risks) / len(recent_risks)
        avg_collision_risk = sum(r['collision_risk'] for r in recent_risks) / len(recent_risks)
        
        # Count decision types
        decision_counts = {}
        for d in recent_decisions:
            action = d['action']
            decision_counts[action] = decision_counts.get(action, 0) + 1
        
        # Calculate most frequent decision
        most_frequent = max(decision_counts.items(), key=lambda x: x[1], default=('maintain', 0))
        
        return {
            'avg_overall_risk': avg_overall_risk,
            'avg_collision_risk': avg_collision_risk,
            'most_frequent_decision': most_frequent[0],
            'decision_counts': decision_counts,
            'record_count': len(recent_risks)
        }
    
    def get_behavior_timeline(self, minutes=5):
        """
        Get a timeline of behavior patterns over the recent period.
        
        Args:
            minutes (int): Number of minutes to include in the timeline
            
        Returns:
            dict: Timeline data for behavior patterns
        """
        if not self.risk_history:
            return {}
        
        # Get specified minutes of data
        current_time = time.time()
        start_time = current_time - (minutes * 60)
        
        # Filter records
        recent_risks = [r for r in self.risk_history if r['timestamp'] > start_time]
        recent_decisions = [d for d in self.decision_history if d['timestamp'] > start_time]
        recent_profiles = [p for p in self.driver_profile_history if p['timestamp'] > start_time]
        
        if not recent_risks or not recent_decisions or not recent_profiles:
            return {}
        
        # Create timeline data structure (1 data point per 10 seconds)
        interval = 10  # seconds
        timeline = []
        
        for t in range(int(start_time), int(current_time) + interval, interval):
            interval_start = t
            interval_end = t + interval
            
            # Get records in this interval
            interval_risks = [r for r in recent_risks if interval_start <= r['timestamp'] < interval_end]
            interval_decisions = [d for d in recent_decisions if interval_start <= d['timestamp'] < interval_end]
            interval_profiles = [p for p in recent_profiles if interval_start <= p['timestamp'] < interval_end]
            
            if not interval_risks and not interval_decisions and not interval_profiles:
                continue
                
            # Calculate averages for this interval
            avg_risk = sum(r['overall_risk'] for r in interval_risks) / len(interval_risks) if interval_risks else 0
            avg_attention = sum(p['attention_score'] for p in interval_profiles) / len(interval_profiles) if interval_profiles else 1.0
            
            # Most common decision in this interval
            decision_counts = {}
            for d in interval_decisions:
                action = d['action']
                decision_counts[action] = decision_counts.get(action, 0) + 1
            
            most_common = max(decision_counts.items(), key=lambda x: x[1], default=('maintain', 0))[0]
            
            # Add interval data point
            timeline.append({
                'timestamp': interval_start,
                'risk_level': avg_risk,
                'attention_level': avg_attention,
                'primary_action': most_common
            })
        
        return {'timeline': timeline}