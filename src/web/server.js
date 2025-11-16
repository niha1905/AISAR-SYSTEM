const express = require('express');
const multer = require('multer');
const fs = require('fs');
const path = require('path');
const http = require('http');
const socketIO = require('socket.io');

// Import our modules
const VideoProcessor = require('./js/video_processor_simple');
const ObjectDetector = require('./js/object_detector');
const LaneDetector = require('./js/lane_detector');
const RiskAssessor = require('./js/risk_assessor');
const Visualizer = require('./js/visualizer_simple');

// Create Express application
const app = express();
const server = http.createServer(app);
const io = socketIO(server);

// Set up storage for uploaded files
const storage = multer.diskStorage({
  destination: (req, file, cb) => {
    const uploadDir = path.join(__dirname, 'uploads');
    // Create the uploads directory if it doesn't exist
    if (!fs.existsSync(uploadDir)) {
      fs.mkdirSync(uploadDir);
    }
    cb(null, uploadDir);
  },
  filename: (req, file, cb) => {
    cb(null, Date.now() + path.extname(file.originalname));
  }
});

const upload = multer({ storage });

// Serve static files from the public directory
app.use(express.static(path.join(__dirname, 'public')));
app.use('/uploads', express.static(path.join(__dirname, 'uploads')));

// Routes
app.get('/', (req, res) => {
  res.sendFile(path.join(__dirname, 'public', 'index.html'));
});

// Handle video upload
app.post('/upload', upload.single('video'), (req, res) => {
  if (!req.file) {
    return res.status(400).json({ error: 'No video file uploaded' });
  }

  const videoPath = req.file.path;
  const socketId = req.body.socketId;
  
  // Send back the video path for processing
  res.json({ 
    success: true, 
    videoPath: videoPath,
    fileName: req.file.filename
  });

  // Start processing the video if we have a socket connection
  if (socketId && io.sockets.sockets.get(socketId)) {
    processVideo(videoPath, socketId);
  }
});

// Socket.IO connection
io.on('connection', (socket) => {
  console.log('Client connected:', socket.id);
  
  socket.on('start-processing', (data) => {
    const { videoPath } = data;
    if (videoPath) {
      processVideo(videoPath, socket.id);
    }
  });

  socket.on('disconnect', () => {
    console.log('Client disconnected:', socket.id);
  });
});

// Video processing function
async function processVideo(videoPath, socketId) {
  try {
    const socket = io.sockets.sockets.get(socketId);
    if (!socket) return;
    
    // Initialize processors
    const videoProcessor = new VideoProcessor(videoPath);
    const objectDetector = new ObjectDetector();
    const laneDetector = new LaneDetector();
    const riskAssessor = new RiskAssessor();
    const visualizer = new Visualizer();
    
    // Get video info
    const videoInfo = await videoProcessor.getVideoInfo();
    socket.emit('video-info', videoInfo);
    
    // Process frames
    let frameCount = 0;
    const totalFrames = videoInfo.frameCount || 100; // Default if not available
    const processEveryNthFrame = 5; // Process every 5th frame for performance
    
    const startTime = Date.now();
    
    // Process frames in batches for better performance
    while (true) {
      const frame = await videoProcessor.getNextFrame();
      if (!frame) break;
      
      frameCount++;
      
      // Only process every Nth frame to improve performance
      if (frameCount % processEveryNthFrame !== 0) continue;
      
      // Perform detection
      const objects = await objectDetector.detect(frame);
      const lanes = await laneDetector.detect(frame);
      const risks = riskAssessor.assess(objects, lanes);
      
      // Instead of visualizing frames with canvas, we'll just simulate it
      // and create a simple mock data URL with frame information
      
      // Create a placeholder data URL (in a real app, this would be an actual image)
      const dataUrl = `data:image/svg+xml;base64,${Buffer.from(`
        <svg width="${frame.width}" height="${frame.height}" xmlns="http://www.w3.org/2000/svg">
          <rect width="100%" height="100%" fill="#333"/>
          <rect y="${frame.height/2}" width="100%" height="${frame.height/2}" fill="#888"/>
          <text x="10" y="30" fill="white" font-family="Arial" font-size="20">Frame ${frameCount}</text>
          <text x="10" y="60" fill="white" font-family="Arial" font-size="16">Objects: ${objects.length}</text>
          <text x="10" y="90" fill="white" font-family="Arial" font-size="16">Risk: ${risks.riskLevel}</text>
        </svg>
      `).toString('base64')}`;
      
      // Calculate progress
      const progress = Math.min(frameCount / totalFrames, 1);
      
      // Send frame to client
      socket.emit('frame', {
        dataUrl,
        frameNumber: frameCount,
        progress,
        objects: objects.length,
        vehicles: objects.filter(obj => ['car', 'truck', 'bus'].includes(obj.class)).length,
        pedestrians: objects.filter(obj => obj.class === 'person').length,
        riskLevel: risks.riskLevel,
        fps: calculateFPS(startTime, Date.now(), frameCount)
      });
    }
    
    // Cleanup
    videoProcessor.release();
    socket.emit('processing-complete', {
      totalFrames: frameCount,
      processingTime: (Date.now() - startTime) / 1000
    });
    
  } catch (error) {
    console.error('Error processing video:', error);
    const socket = io.sockets.sockets.get(socketId);
    if (socket) {
      socket.emit('error', { message: error.message });
    }
  }
}

// Helper function to calculate frames per second
function calculateFPS(startTime, currentTime, frameCount) {
  const elapsedSeconds = (currentTime - startTime) / 1000;
  return elapsedSeconds > 0 ? frameCount / elapsedSeconds : 0;
}

// Start the server
const PORT = process.env.PORT || 5000;
server.listen(PORT, '0.0.0.0', () => {
  console.log(`Server running on port ${PORT}`);
});