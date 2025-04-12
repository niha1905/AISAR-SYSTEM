class RiskAssessor {
  /**
   * Assesses risk based on object proximity, lane position, and other factors
   * @param {Object} options - Configuration options
   * @param {number} options.proximityThreshold - Proximity threshold for risk assessment (pixels)
   */
  constructor(options = {}) {
    // Risk thresholds (in pixels)
    this.proximityHighRisk = options.proximityHighRisk || 100;
    this.proximityMediumRisk = options.proximityMediumRisk || 200;
    this.laneDeviationHighRisk = options.laneDeviationHighRisk || 50;
    this.laneDeviationMediumRisk = options.laneDeviationMediumRisk || 30;
    
    // Risk level definitions
    this.riskLevels = {
      0: "None",
      1: "Low",
      2: "Medium",
      3: "High"
    };
  }

  /**
   * Assess risk based on detected objects and lanes
   * @param {Array} objects - List of detected objects
   * @param {Array} lanes - List of detected lanes
   * @returns {Object} Risk assessment results
   */
  assess(objects, lanes) {
    if (!objects || objects.length === 0) {
      return { riskLevel: "None", riskDetails: "No objects detected" };
    }
    
    // Initialize risk score
    let riskScore = 0;
    const riskDetails = [];
    
    // Assess proximity between objects
    const proximityScore = this._assessObjectProximity(objects);
    riskScore = Math.max(riskScore, proximityScore);
    
    if (proximityScore > 0) {
      riskDetails.push(`Object proximity: ${this.riskLevels[proximityScore]}`);
    }
    
    // Assess lane deviation if lanes are detected
    if (lanes && lanes.length > 0) {
      // Calculate frame center based on lanes
      const frameWidth = this._estimateFrameWidth(lanes);
      const frameCenterX = this._estimateFrameCenterX(lanes, frameWidth);
      
      const laneScore = this._assessLanePosition(objects, lanes, frameCenterX);
      riskScore = Math.max(riskScore, laneScore);
      
      if (laneScore > 0) {
        riskDetails.push(`Lane deviation: ${this.riskLevels[laneScore]}`);
      }
    }
    
    // Convert risk score to risk level
    const riskLevel = this.riskLevels[riskScore];
    
    return {
      riskLevel,
      riskScore,
      riskDetails: riskDetails.join(", ") || "No significant risks detected"
    };
  }

  /**
   * Assess risk based on proximity between objects
   * @param {Array} objects - List of detected objects
   * @returns {number} Risk score (0-3)
   */
  _assessObjectProximity(objects) {
    if (objects.length < 2) {
      return 0;
    }
    
    // Calculate distances between all pairs of objects
    let minDistance = Infinity;
    
    for (let i = 0; i < objects.length; i++) {
      for (let j = i + 1; j < objects.length; j++) {
        // Get object centers
        const center1 = objects[i].center;
        const center2 = objects[j].center;
        
        // Calculate Euclidean distance
        const distance = Math.sqrt(
          (center1[0] - center2[0])**2 + 
          (center1[1] - center2[1])**2
        );
        
        // Update minimum distance
        minDistance = Math.min(minDistance, distance);
      }
    }
    
    // Determine risk level based on minimum distance
    if (minDistance < this.proximityHighRisk) {
      return 3; // High risk
    } else if (minDistance < this.proximityMediumRisk) {
      return 2; // Medium risk
    } else if (minDistance < this.proximityMediumRisk * 1.5) {
      return 1; // Low risk
    } else {
      return 0; // No risk
    }
  }

  /**
   * Assess risk based on object positions relative to lane markings
   * @param {Array} objects - List of detected objects
   * @param {Array} lanes - List of detected lanes
   * @param {number} frameCenterX - X-coordinate of the frame center
   * @returns {number} Risk score (0-3)
   */
  _assessLanePosition(objects, lanes, frameCenterX) {
    if (!lanes || !objects || objects.length === 0) {
      return 0;
    }
    
    // Find lane centers if possible
    let leftLane = null;
    let rightLane = null;
    
    for (const lane of lanes) {
      if (lane.side === 'left') {
        leftLane = lane;
      } else if (lane.side === 'right') {
        rightLane = lane;
      }
    }
    
    // Calculate lane center
    let laneCenterX = frameCenterX;
    
    // If we have both lanes, we can calculate the lane center
    if (leftLane && rightLane) {
      // Use bottom points (closest to the camera) for lane center calculation
      const leftBottom = leftLane.points[0];
      const rightBottom = rightLane.points[0];
      laneCenterX = Math.floor((leftBottom[0] + rightBottom[0]) / 2);
    }
    // If we only have one lane, estimate lane center
    else if (leftLane) {
      // Assume standard lane width
      const leftBottom = leftLane.points[0];
      laneCenterX = leftBottom[0] + 200; // Estimate lane center
    } else if (rightLane) {
      const rightBottom = rightLane.points[0];
      laneCenterX = rightBottom[0] - 200; // Estimate lane center
    }
    
    // Assess each object's position relative to the lane center
    let maxDeviationScore = 0;
    
    for (const obj of objects) {
      if (['car', 'bus', 'truck'].includes(obj.class)) { // Only assess vehicles
        const centerX = obj.center[0];
        
        // Calculate deviation from lane center
        const deviation = Math.abs(centerX - laneCenterX);
        
        // Determine risk level based on deviation
        let deviationScore = 0;
        
        if (deviation > this.laneDeviationHighRisk) {
          deviationScore = 3; // High risk
        } else if (deviation > this.laneDeviationMediumRisk) {
          deviationScore = 2; // Medium risk
        } else if (deviation > this.laneDeviationMediumRisk * 0.5) {
          deviationScore = 1; // Low risk
        }
        
        maxDeviationScore = Math.max(maxDeviationScore, deviationScore);
      }
    }
    
    return maxDeviationScore;
  }

  /**
   * Estimate frame width based on detected lanes
   * @param {Array} lanes - List of detected lanes
   * @returns {number} Estimated frame width
   */
  _estimateFrameWidth(lanes) {
    if (!lanes || lanes.length === 0) {
      return 640; // Default width
    }
    
    let maxX = 0;
    
    for (const lane of lanes) {
      for (const point of lane.points) {
        maxX = Math.max(maxX, point[0]);
      }
    }
    
    return Math.max(640, maxX * 1.2); // Ensure a reasonable width
  }

  /**
   * Estimate frame center X-coordinate based on lanes
   * @param {Array} lanes - List of detected lanes
   * @param {number} frameWidth - Estimated frame width
   * @returns {number} Estimated frame center X-coordinate
   */
  _estimateFrameCenterX(lanes, frameWidth) {
    if (!lanes || lanes.length < 2) {
      return frameWidth / 2; // Default to middle of frame
    }
    
    let leftLane = null;
    let rightLane = null;
    
    for (const lane of lanes) {
      if (lane.side === 'left') {
        leftLane = lane;
      } else if (lane.side === 'right') {
        rightLane = lane;
      }
    }
    
    if (leftLane && rightLane) {
      // Use bottom points (closest to the camera) for center calculation
      const leftX = leftLane.points[0][0];
      const rightX = rightLane.points[0][0];
      return Math.floor((leftX + rightX) / 2);
    }
    
    return frameWidth / 2; // Default to middle of frame
  }
}

module.exports = RiskAssessor;