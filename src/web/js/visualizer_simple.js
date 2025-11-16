class Visualizer {
  /**
   * Handles visualization information for detection results
   */
  constructor() {
    this.colors = {
      car: '#ff0000',      // Red
      truck: '#ff0000',    // Red
      bus: '#ff0000',      // Red
      person: '#00ff00',   // Green
      bicycle: '#0080ff',  // Light Blue
      motorcycle: '#0080ff' // Light Blue
    };
  }

  /**
   * Create visualization data for the client based on detection results
   * @param {Object} frame - The original frame to visualize on
   * @param {Object} results - Detection and analysis results
   * @returns {Object} Visualization data for client rendering
   */
  visualizeFrame(frame, results) {
    if (!frame || !results) {
      return {
        objects: [],
        lanes: [],
        risk: 'None'
      };
    }
    
    // In a real implementation, this would create a visual representation 
    // of the detection results on the frame.
    // For our simplified approach, we'll just return the data to be visualized
    
    return {
      // Format objects for visualization
      objects: results.objects ? results.objects.map(obj => ({
        id: obj.id,
        class: obj.class,
        confidence: obj.confidence,
        box: obj.box,
        color: this.colors[obj.class] || '#808080'
      })) : [],
      
      // Format lanes for visualization
      lanes: results.lanes ? results.lanes.map(lane => ({
        side: lane.side,
        points: lane.points,
        confidence: lane.confidence,
        color: lane.side === 'left' ? '#0000ff' : '#0000ff'
      })) : [],
      
      // Risk information
      risk: {
        level: results.riskLevel || 'None',
        details: results.riskDetails || '',
        color: this._getRiskColor(results.riskLevel)
      }
    };
  }
  
  /**
   * Get color for risk level
   * @param {string} riskLevel - Risk level string
   * @returns {string} Color hex code
   */
  _getRiskColor(riskLevel) {
    switch(riskLevel) {
      case 'High': return '#ff0000';
      case 'Medium': return '#ffa500';
      case 'Low': return '#ffff00';
      default: return '#00ff00';
    }
  }
}

module.exports = Visualizer;