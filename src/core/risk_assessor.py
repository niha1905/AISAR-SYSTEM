import numpy as np

class RiskAssessor:
    """
    Assesses risk based on object detection and lane detection results.
    """
    
    def __init__(self, proximity_threshold=150):
        """
        Initialize the risk assessor with parameters.
        
        Args:
            proximity_threshold (int): Distance threshold for proximity risk
        """
        self.proximity_threshold = proximity_threshold
        
        # Risk factors
        self.proximity_weight = 0.6  # Weight for proximity risks
        self.lane_deviation_weight = 0.4  # Weight for lane deviation risks
        
        # Overall risk score (0-10)
        self.overall_risk = 0
        
        # Threshold distances for different risk levels
        self.risk_thresholds = {
            'high': proximity_threshold * 0.5,
            'medium': proximity_threshold * 0.75,
            'low': proximity_threshold
        }
    
    def assess(self, objects, lanes):
        """
        Assess risks based on detected objects and lanes.
        
        Args:
            objects (list): List of dictionaries containing object detection results
            lanes (list): List of dictionaries containing lane detection results
            
        Returns:
            list: List of dictionaries containing risk assessment results
        """
        risks = []
        
        # Calculate proximity risks between objects
        proximity_risks = self._assess_proximity_risks(objects)
        risks.extend(proximity_risks)
        
        # Calculate lane deviation risks
        lane_risks = self._assess_lane_deviation_risks(objects, lanes)
        risks.extend(lane_risks)
        
        # Calculate overall risk
        self._calculate_overall_risk(risks)
        
        return risks
    
    def _assess_proximity_risks(self, objects):
        """
        Assess risks based on proximity between objects.
        
        Args:
            objects (list): List of dictionaries containing object detection results
            
        Returns:
            list: List of dictionaries containing proximity risk results
        """
        proximity_risks = []
        
        # Check proximity between each pair of objects
        for i in range(len(objects)):
            for j in range(i+1, len(objects)):
                obj1 = objects[i]
                obj2 = objects[j]
                
                # Get centers
                center1 = obj1['center']
                center2 = obj2['center']
                
                # Calculate Euclidean distance
                distance = np.sqrt((center1[0] - center2[0])**2 + (center1[1] - center2[1])**2)
                
                # Determine risk level based on distance
                risk_level = self._get_risk_level(distance)
                
                if risk_level != 'none':
                    risk = {
                        'type': 'proximity',
                        'objects': [obj1['id'], obj2['id']],
                        'distance': distance,
                        'level': risk_level,
                        'score': self._risk_level_to_score(risk_level)
                    }
                    proximity_risks.append(risk)
        
        return proximity_risks
    
    def _assess_lane_deviation_risks(self, objects, lanes):
        """
        Assess risks based on object deviation from lanes.
        
        Args:
            objects (list): List of dictionaries containing object detection results
            lanes (list): List of dictionaries containing lane detection results
            
        Returns:
            list: List of dictionaries containing lane deviation risk results
        """
        lane_risks = []
        
        # Find lane center information
        lane_center = None
        lane_width = None
        
        for lane in lanes:
            if lane['type'] == 'center':
                lane_center = lane['position']
                lane_width = lane['width']
                break
        
        # If lane center not found, can't assess lane deviation
        if lane_center is None or lane_width is None:
            return lane_risks
        
        # Check each object for lane deviation
        for obj in objects:
            # Skip pedestrians - they're expected to be outside lanes
            if obj['class'] == 'person':
                continue
                
            # Get object center
            center_x = obj['center'][0]
            
            # Calculate deviation from lane center as a percentage of lane width
            deviation = abs(center_x - lane_center) / (lane_width * 0.5)
            
            # Determine risk level based on deviation
            risk_level = 'none'
            
            if deviation > 0.9:  # Object significantly outside lane
                risk_level = 'high'
            elif deviation > 0.7:  # Object partially outside lane
                risk_level = 'medium'
            elif deviation > 0.5:  # Object close to lane edge
                risk_level = 'low'
            
            if risk_level != 'none':
                risk = {
                    'type': 'lane_deviation',
                    'object': obj['id'],
                    'deviation': deviation,
                    'level': risk_level,
                    'score': self._risk_level_to_score(risk_level)
                }
                lane_risks.append(risk)
        
        return lane_risks
    
    def _calculate_overall_risk(self, risks):
        """
        Calculate an overall risk score based on all identified risks.
        
        Args:
            risks (list): List of dictionaries containing risk assessment results
        """
        if not risks:
            self.overall_risk = 0
            print("Risk Assessor: No risks detected, setting overall_risk to 0")
            return
        
        # Separate risks by type
        proximity_risks = [r for r in risks if r['type'] == 'proximity']
        lane_risks = [r for r in risks if r['type'] == 'lane_deviation']
        
        # Calculate max risk scores by type
        max_proximity_score = max([r['score'] for r in proximity_risks]) if proximity_risks else 0
        max_lane_score = max([r['score'] for r in lane_risks]) if lane_risks else 0
        
        # Weight and combine scores
        weighted_score = (
            self.proximity_weight * max_proximity_score +
            self.lane_deviation_weight * max_lane_score
        )
        
        # Scale to 0-10 range
        self.overall_risk = min(10, weighted_score * 10)
        print(f"Risk Assessor: Calculated overall_risk = {self.overall_risk:.2f} from {len(risks)} risks")
    
    def get_overall_risk(self):
        """
        Get the overall risk score.
        
        Returns:
            float: Overall risk score (0-10)
        """
        # Ensure the risk value is properly calculated and not zero when it should have a value
        if hasattr(self, 'overall_risk'):
            return self.overall_risk
        else:
            return 0.0
    
    def _get_risk_level(self, distance):
        """
        Determine risk level based on distance.
        
        Args:
            distance (float): Distance between objects
            
        Returns:
            str: Risk level ('high', 'medium', 'low', or 'none')
        """
        if distance < self.risk_thresholds['high']:
            return 'high'
        elif distance < self.risk_thresholds['medium']:
            return 'medium'
        elif distance < self.risk_thresholds['low']:
            return 'low'
        else:
            return 'none'
    
    def _risk_level_to_score(self, risk_level):
        """
        Convert risk level to numerical score.
        
        Args:
            risk_level (str): Risk level ('high', 'medium', 'low', or 'none')
            
        Returns:
            float: Risk score (0-1)
        """
        if risk_level == 'high':
            return 1.0
        elif risk_level == 'medium':
            return 0.6
        elif risk_level == 'low':
            return 0.3
        else:
            return 0.0

    def assess_risk(self, objects, lanes):
        """
        Assess risk based on detected objects and lanes.
        
        Args:
            objects (list): List of detected objects
            lanes (list): List of detected lanes
            
        Returns:
            dict: Risk assessment results
        """
        # Initialize risk components
        proximity_risk = 0.0
        lane_deviation_risk = 0.0
        speed_risk = 0.0
        
        # Calculate proximity risk
        if objects:
            min_distance = min(obj.get('distance', float('inf')) for obj in objects)
            if min_distance < 50:
                proximity_risk = 8.0
            elif min_distance < 100:
                proximity_risk = 6.0
            elif min_distance < 150:
                proximity_risk = 4.0
            elif min_distance < 200:
                proximity_risk = 2.0
            else:
                proximity_risk = 0.0
                
        # Calculate lane deviation risk
        if lanes:
            lane_deviations = [lane.get('deviation', 0) for lane in lanes]
            if lane_deviations:
                avg_deviation = sum(lane_deviations) / len(lane_deviations)
                if avg_deviation > 30:
                    lane_deviation_risk = 7.0
                elif avg_deviation > 20:
                    lane_deviation_risk = 5.0
                elif avg_deviation > 10:
                    lane_deviation_risk = 3.0
                else:
                    lane_deviation_risk = 0.0
                    
        # Calculate overall risk with weights
        weights = {
            'proximity': 0.5,
            'lane_deviation': 0.3,
            'speed': 0.2
        }
        
        overall_risk = (
            proximity_risk * weights['proximity'] +
            lane_deviation_risk * weights['lane_deviation'] +
            speed_risk * weights['speed']
        )
        
        # Cap the overall risk at 10.0
        overall_risk = min(10.0, overall_risk)
        
        return {
            'overall_risk': overall_risk,
            'proximity_risk': proximity_risk,
            'lane_deviation_risk': lane_deviation_risk,
            'speed_risk': speed_risk
        }
