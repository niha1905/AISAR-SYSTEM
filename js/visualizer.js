const { createCanvas } = require('canvas');

class Visualizer {
  /**
   * Handles visualization of detection results on video frames
   */
  constructor() {
    // Color definitions (R, G, B)
    this.colors = {
      car: [255, 0, 0],          // Red
      truck: [255, 0, 0],        // Red
      bus: [255, 0, 0],          // Red
      person: [0, 255, 0],       // Green
      bicycle: [0, 128, 255],    // Light Blue
      motorcycle: [0, 128, 255], // Light Blue
      lane_left: [0, 0, 255],    // Blue
      lane_right: [0, 0, 255],   // Blue
      risk_high: [255, 0, 0],    // Red
      risk_medium: [255, 165, 0], // Orange
      risk_low: [255, 255, 0],   // Yellow
      text_bg: [0, 0, 0]         // Black
    };
    
    // Line and text settings
    this.lineThickness = 2;
    this.textSize = 14;
    this.textPadding = 5;
  }

  /**
   * Create visualization overlays on a frame based on detection results
   * @param {Object} frame - The original frame to visualize on
   * @param {Object} results - Detection and analysis results
   * @param {boolean} showBoundingBoxes - Whether to show object bounding boxes
   * @param {boolean} showLanes - Whether to show lane markings
   * @param {boolean} showRiskIndicators - Whether to show risk indicators
   * @returns {Object} Frame with visualization overlays
   */
  visualizeFrame(frame, results, showBoundingBoxes = true, showLanes = true, showRiskIndicators = true) {
    if (!frame || !results) {
      return frame;
    }
    
    // Create a canvas for visualization
    const canvas = createCanvas(frame.width, frame.height);
    const ctx = canvas.getContext('2d');
    
    // Draw the original frame
    // In a real implementation, we'd convert the frame data to an image
    // For demo purposes, we'll use a basic representation
    ctx.fillStyle = '#333';
    ctx.fillRect(0, 0, frame.width, frame.height);
    
    // Draw objects
    if (showBoundingBoxes && results.objects) {
      this._drawObjects(ctx, results.objects);
    }
    
    // Draw lanes
    if (showLanes && results.lanes) {
      this._drawLanes(ctx, results.lanes);
    }
    
    // Draw risk indicators
    if (showRiskIndicators && results.riskLevel) {
      this._drawRiskIndicators(ctx, results);
    }
    
    // Add status text
    this._addStatusText(ctx, results, frame.width, frame.height);
    
    // Return the visualization
    return ctx.getImageData(0, 0, frame.width, frame.height);
  }

  /**
   * Draw bounding boxes and labels for detected objects
   * @param {CanvasRenderingContext2D} ctx - Canvas context to draw on
   * @param {Array} objects - List of detected objects
   */
  _drawObjects(ctx, objects) {
    for (const obj of objects) {
      // Get object properties
      const objClass = obj.class;
      const confidence = obj.confidence;
      const [x1, y1, x2, y2] = obj.box;
      
      // Get color for this object class
      const color = this.colors[objClass] || [128, 128, 128]; // Default to gray if class not in colors
      const colorStr = `rgb(${color[0]}, ${color[1]}, ${color[2]})`;
      
      // Draw bounding box
      ctx.strokeStyle = colorStr;
      ctx.lineWidth = this.lineThickness;
      ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
      
      // Prepare label text
      const label = `${objClass}: ${confidence.toFixed(2)}`;
      
      // Get text size
      ctx.font = `${this.textSize}px Arial`;
      const textWidth = ctx.measureText(label).width;
      
      // Draw label background
      ctx.fillStyle = 'rgba(0, 0, 0, 0.7)';
      ctx.fillRect(
        x1,
        y1 - this.textSize - this.textPadding * 2,
        textWidth + this.textPadding * 2,
        this.textSize + this.textPadding * 2
      );
      
      // Draw label text
      ctx.fillStyle = colorStr;
      ctx.fillText(
        label,
        x1 + this.textPadding,
        y1 - this.textPadding
      );
    }
  }

  /**
   * Draw lane markings and labels
   * @param {CanvasRenderingContext2D} ctx - Canvas context to draw on
   * @param {Array} lanes - List of detected lanes
   */
  _drawLanes(ctx, lanes) {
    for (const lane of lanes) {
      // Get lane properties
      const side = lane.side;
      const points = lane.points;
      const confidence = lane.confidence || 0.0;
      
      // Get color based on lane side
      const color = this.colors[`lane_${side}`] || [0, 0, 255]; // Default to blue
      const colorStr = `rgb(${color[0]}, ${color[1]}, ${color[2]})`;
      
      // Draw lane line
      ctx.strokeStyle = colorStr;
      ctx.lineWidth = this.lineThickness * 2;
      ctx.beginPath();
      ctx.moveTo(points[0][0], points[0][1]);
      ctx.lineTo(points[1][0], points[1][1]);
      ctx.stroke();
      
      // Prepare label text
      const label = `${side.charAt(0).toUpperCase() + side.slice(1)} lane: ${confidence.toFixed(2)}`;
      
      // Draw label at the top of the lane line
      ctx.font = `${this.textSize}px Arial`;
      ctx.fillStyle = colorStr;
      ctx.fillText(
        label,
        points[1][0] + 10,
        points[1][1] + 20
      );
    }
  }

  /**
   * Draw risk indicators on the frame
   * @param {CanvasRenderingContext2D} ctx - Canvas context to draw on
   * @param {Object} results - Analysis results containing risk information
   */
  _drawRiskIndicators(ctx, results) {
    const riskLevel = results.riskLevel || "None";
    const riskDetails = results.riskDetails || "";
    
    // Get color based on risk level
    let color;
    
    if (riskLevel === "High") {
      color = this.colors.risk_high;
    } else if (riskLevel === "Medium") {
      color = this.colors.risk_medium;
    } else if (riskLevel === "Low") {
      color = this.colors.risk_low;
    } else {
      return; // No risk to display
    }
    
    const colorStr = `rgb(${color[0]}, ${color[1]}, ${color[2]})`;
    const width = ctx.canvas.width;
    
    // Draw risk indicator box at the top of the frame
    const boxHeight = 40;
    
    // Add semi-transparency to the box
    ctx.fillStyle = `rgba(${color[0]}, ${color[1]}, ${color[2]}, 0.7)`;
    ctx.fillRect(0, 0, width, boxHeight);
    
    // Draw risk level text
    const riskText = `Risk Level: ${riskLevel}`;
    ctx.font = 'bold 16px Arial';
    ctx.fillStyle = 'white';
    ctx.fillText(riskText, 10, 25);
    
    // Draw risk details if available
    if (riskDetails) {
      ctx.font = '14px Arial';
      ctx.fillText(riskDetails, width / 2, 25);
    }
  }

  /**
   * Add status text with detection statistics
   * @param {CanvasRenderingContext2D} ctx - Canvas context to draw on
   * @param {Object} results - Analysis results
   * @param {number} width - Frame width
   * @param {number} height - Frame height
   */
  _addStatusText(ctx, results, width, height) {
    // Count objects by class
    const objectCounts = {};
    
    if (results.objects) {
      for (const obj of results.objects) {
        const objClass = obj.class;
        objectCounts[objClass] = (objectCounts[objClass] || 0) + 1;
      }
    }
    
    // Prepare status text
    const statusLines = [];
    
    // Add object counts
    if (Object.keys(objectCounts).length > 0) {
      const objectsText = "Objects: " + Object.entries(objectCounts)
        .map(([cls, count]) => `${count} ${cls}`)
        .join(", ");
      statusLines.push(objectsText);
    }
    
    // Add lane count
    if (results.lanes) {
      const lanesText = `Lanes: ${results.lanes.length}`;
      statusLines.push(lanesText);
    }
    
    // Draw status text at the bottom of the frame
    ctx.font = '14px Arial';
    let yPosition = height - 20;
    
    for (const line of statusLines) {
      ctx.fillStyle = 'rgba(0, 0, 0, 0.7)';
      const textWidth = ctx.measureText(line).width;
      ctx.fillRect(10, yPosition - 14, textWidth + 10, 18);
      
      ctx.fillStyle = 'white';
      ctx.fillText(line, 15, yPosition);
      yPosition -= 25;
    }
  }
}

module.exports = Visualizer;