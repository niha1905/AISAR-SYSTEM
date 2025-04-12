class RiskAssessor {
  /**
   * Assesses risk based on object detection and lane detection results
   * @param {Object} options - Configuration options
   * @param {number} options.proximityThreshold - Distance threshold for proximity risk (in pixels)
   */
  constructor(options = {}) {
    this.proximityThreshold = options.proximityThreshold || 150;
    this.overallRiskScore = 0;
    this.riskFactors = [];
  }

  /**
   * Assess risks based on detected objects and lanes
   * @param {Array} objects - List of detected objects
   * @param {Array} lanes - List of detected lanes
   * @returns {Object} Risk assessment results
   */
  assess(objects, lanes) {
    // Reset risk factors
    this.riskFactors = [];
    
    // Assess proximity risks between objects
    const proximityRisks = this._assessProximityRisks(objects);
    this.riskFactors.push(...proximityRisks);
    
    // Assess lane deviation risks
    const laneDeviationRisks = this._assessLaneDeviationRisks(objects, lanes);
    this.riskFactors.push(...laneDeviationRisks);
    
    // Calculate overall risk score
    this._calculateOverallRisk(this.riskFactors);
    
    // Determine risk level based on overall score
    let riskLevel = 'None';
    if (this.overallRiskScore > 7.5) {
      riskLevel = 'High';
    } else if (this.overallRiskScore > 5) {
      riskLevel = 'Medium';
    } else if (this.overallRiskScore > 2.5) {
      riskLevel = 'Low';
    }
    
    // Prepare risk details
    const riskDetails = this.riskFactors.map(risk => risk.description).join(', ');
    
    return {
      riskLevel,
      riskScore: this.overallRiskScore,
      riskFactors: this.riskFactors,
      riskDetails
    };
  }

  /**
   * Assess risks based on proximity between objects
   * @param {Array} objects - List of detected objects
   * @returns {Array} List of proximity risk factors
   */
  _assessProximityRisks(objects) {
    const proximityRisks = [];
    
    // Check proximity between all pairs of objects
    for (let i = 0; i < objects.length; i++) {
      for (let j = i + 1; j < objects.length; j++) {
        const obj1 = objects[i];
        const obj2 = objects[j];
        
        // Calculate center points
        const centerX1 = obj1.center ? obj1.center[0] : (obj1.box[0] + obj1.box[2]) / 2;
        const centerY1 = obj1.center ? obj1.center[1] : (obj1.box[1] + obj1.box[3]) / 2;
        const centerX2 = obj2.center ? obj2.center[0] : (obj2.box[0] + obj2.box[2]) / 2;
        const centerY2 = obj2.center ? obj2.center[1] : (obj2.box[1] + obj2.box[3]) / 2;
        
        // Calculate distance between objects
        const distance = Math.sqrt(
          (centerX2 - centerX1) ** 2 + 
          (centerY2 - centerY1) ** 2
        );
        
        // Determine risk level based on distance
        const riskLevel = this._getRiskLevel(distance);
        
        // If there's a risk, add it to the list
        if (riskLevel !== 'none') {
          proximityRisks.push({
            type: 'proximity',
            objects: [obj1.id, obj2.id],
            objectClasses: [obj1.class, obj2.class],
            distance,
            riskLevel,
            riskScore: this._riskLevelToScore(riskLevel),
            description: `${riskLevel} proximity risk between ${obj1.class} and ${obj2.class}`
          });
        }
      }
    }
    
    return proximityRisks;
  }

  /**
   * Assess risks based on object deviation from lanes
   * @param {Array} objects - List of detected objects
   * @param {Array} lanes - List of detected lanes
   * @returns {Array} List of lane deviation risk factors
   */
  _assessLaneDeviationRisks(objects, lanes) {
    const laneDeviationRisks = [];
    
    // Only assess vehicles for lane deviation
    const vehicles = objects.filter(obj => 
      ['car', 'truck', 'bus', 'motorcycle'].includes(obj.class)
    );
    
    // Skip if no lanes detected
    if (!lanes || lanes.length === 0) {
      return laneDeviationRisks;
    }
    
    // For each vehicle, check its position relative to lanes
    for (const vehicle of vehicles) {
      // Get vehicle center
      const centerX = vehicle.center ? vehicle.center[0] : (vehicle.box[0] + vehicle.box[2]) / 2;
      const centerY = vehicle.center ? vehicle.center[1] : (vehicle.box[1] + vehicle.box[3]) / 2;
      
      // Calculate distance to nearest lane
      let minDistance = Infinity;
      let nearestLane = null;
      
      for (const lane of lanes) {
        const points = lane.points;
        
        // Calculate distance from point to line segment
        for (let i = 0; i < points.length - 1; i++) {
          const [x1, y1] = points[i];
          const [x2, y2] = points[i + 1];
          
          const distance = this._distanceToLineSegment(centerX, centerY, x1, y1, x2, y2);
          
          if (distance < minDistance) {
            minDistance = distance;
            nearestLane = lane;
          }
        }
      }
      
      // If we found a nearest lane, assess risk
      if (nearestLane) {
        // For this demo, consider any distance under 30px as a risk
        if (minDistance < 30) {
          const riskLevel = this._getRiskLevel(minDistance * 3); // Scale distance for risk level
          
          laneDeviationRisks.push({
            type: 'lane_deviation',
            objectId: vehicle.id,
            objectClass: vehicle.class,
            laneType: nearestLane.side,
            distance: minDistance,
            riskLevel,
            riskScore: this._riskLevelToScore(riskLevel) * 0.8, // Slightly lower risk than proximity
            description: `${riskLevel} lane deviation risk for ${vehicle.class}`
          });
        }
      }
    }
    
    return laneDeviationRisks;
  }

  /**
   * Calculate overall risk score based on all identified risks
   * @param {Array} risks - List of risk factors
   */
  _calculateOverallRisk(risks) {
    if (risks.length === 0) {
      this.overallRiskScore = 0;
      return;
    }
    
    // Calculate weighted average of risk scores
    let totalScore = 0;
    let totalWeight = 0;
    
    for (const risk of risks) {
      // Proximity risks are weighted more heavily
      const weight = risk.type === 'proximity' ? 1.5 : 1.0;
      totalScore += risk.riskScore * weight;
      totalWeight += weight;
    }
    
    this.overallRiskScore = totalWeight > 0 ? (totalScore / totalWeight) * 10 : 0;
  }

  /**
   * Get the overall risk score
   * @returns {number} Overall risk score (0-10)
   */
  getOverallRisk() {
    return this.overallRiskScore;
  }

  /**
   * Determine risk level based on distance
   * @param {number} distance - Distance between objects
   * @returns {string} Risk level ('high', 'medium', 'low', or 'none')
   */
  _getRiskLevel(distance) {
    if (distance < this.proximityThreshold * 0.3) {
      return 'high';
    } else if (distance < this.proximityThreshold * 0.6) {
      return 'medium';
    } else if (distance < this.proximityThreshold) {
      return 'low';
    } else {
      return 'none';
    }
  }

  /**
   * Convert risk level to numerical score
   * @param {string} riskLevel - Risk level ('high', 'medium', 'low', or 'none')
   * @returns {number} Risk score (0-1)
   */
  _riskLevelToScore(riskLevel) {
    switch (riskLevel) {
      case 'high': return 1.0;
      case 'medium': return 0.7;
      case 'low': return 0.4;
      case 'none': return 0.0;
      default: return 0.0;
    }
  }

  /**
   * Calculate distance from a point to a line segment
   * @param {number} px - Point x-coordinate
   * @param {number} py - Point y-coordinate
   * @param {number} x1 - Line segment start x-coordinate
   * @param {number} y1 - Line segment start y-coordinate
   * @param {number} x2 - Line segment end x-coordinate
   * @param {number} y2 - Line segment end y-coordinate
   * @returns {number} Distance from point to line segment
   */
  _distanceToLineSegment(px, py, x1, y1, x2, y2) {
    const A = px - x1;
    const B = py - y1;
    const C = x2 - x1;
    const D = y2 - y1;
  
    const dot = A * C + B * D;
    const lenSq = C * C + D * D;
    let param = -1;
  
    if (lenSq !== 0) {
      param = dot / lenSq;
    }
  
    let xx, yy;
  
    if (param < 0) {
      xx = x1;
      yy = y1;
    } else if (param > 1) {
      xx = x2;
      yy = y2;
    } else {
      xx = x1 + param * C;
      yy = y1 + param * D;
    }
  
    const dx = px - xx;
    const dy = py - yy;
  
    return Math.sqrt(dx * dx + dy * dy);
  }
}

module.exports = RiskAssessor;