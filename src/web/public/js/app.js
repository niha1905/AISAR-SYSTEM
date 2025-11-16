// Connect to Socket.IO server
const socket = io();
const socketId = socket.id;

// DOM elements
const videoFile = document.getElementById('videoFile');
const uploadForm = document.getElementById('uploadForm');
const uploadBtn = document.getElementById('uploadBtn');
const socketIdInput = document.getElementById('socketId');
const videoPlaceholder = document.getElementById('videoPlaceholder');
const videoCanvas = document.getElementById('videoCanvas');
const progressBar = document.getElementById('progressBar');
const statsContainer = document.getElementById('statsContainer');
const statsText = document.getElementById('statsText');
const vehicleCount = document.getElementById('vehicleCount');
const pedestrianCount = document.getElementById('pedestrianCount');
const riskLevel = document.getElementById('riskLevel');
const fpsMetric = document.getElementById('fpsMetric');

// Control elements
const objectConfidence = document.getElementById('objectConfidence');
const objectConfidenceValue = document.getElementById('objectConfidenceValue');
const laneConfidence = document.getElementById('laneConfidence');
const laneConfidenceValue = document.getElementById('laneConfidenceValue');
const proximityThreshold = document.getElementById('proximityThreshold');
const proximityThresholdValue = document.getElementById('proximityThresholdValue');
const detectObjects = document.getElementById('detectObjects');
const detectLanes = document.getElementById('detectLanes');
const assessRisk = document.getElementById('assessRisk');

// Canvas context
const ctx = videoCanvas.getContext('2d');

// Track current video processing
let currentVideoPath = null;
let isProcessing = false;

// Update value displays for sliders
objectConfidence.addEventListener('input', () => {
  objectConfidenceValue.textContent = objectConfidence.value;
  updateSettings();
});

laneConfidence.addEventListener('input', () => {
  laneConfidenceValue.textContent = laneConfidence.value;
  updateSettings();
});

proximityThreshold.addEventListener('input', () => {
  proximityThresholdValue.textContent = proximityThreshold.value;
  updateSettings();
});

// Update detection toggles
[detectObjects, detectLanes, assessRisk].forEach(toggle => {
  toggle.addEventListener('change', updateSettings);
});

// Set socket ID in form
socket.on('connect', () => {
  socketIdInput.value = socket.id;
  console.log('Connected to server, socket ID:', socket.id);
});

// Handle video upload
uploadForm.addEventListener('submit', async (e) => {
  e.preventDefault();
  
  if (!videoFile.files.length) {
    alert('Please select a video file');
    return;
  }
  
  const file = videoFile.files[0];
  const formData = new FormData();
  formData.append('video', file);
  formData.append('socketId', socket.id);
  
  // Disable upload button during upload
  uploadBtn.disabled = true;
  uploadBtn.textContent = 'Uploading...';
  
  try {
    const response = await fetch('/upload', {
      method: 'POST',
      body: formData
    });
    
    if (!response.ok) {
      throw new Error('Video upload failed');
    }
    
    const data = await response.json();
    
    if (data.success) {
      // Show video container and hide placeholder
      videoPlaceholder.style.display = 'none';
      videoCanvas.style.display = 'block';
      
      // Reset progress and stats
      progressBar.style.width = '0%';
      progressBar.textContent = '0%';
      statsContainer.style.display = 'block';
      statsText.textContent = 'Processing...';
      
      // Store video path
      currentVideoPath = data.videoPath;
      isProcessing = true;
      
      // Start processing
      socket.emit('start-processing', { videoPath: data.videoPath });
      
      uploadBtn.textContent = 'Processing...';
    } else {
      throw new Error(data.error || 'Upload failed');
    }
  } catch (error) {
    console.error('Error uploading video:', error);
    alert('Error uploading video: ' + error.message);
    
    // Reset upload button
    uploadBtn.disabled = false;
    uploadBtn.textContent = 'Upload & Analyze';
  }
});

// Handle video info from server
socket.on('video-info', (info) => {
  console.log('Video info received:', info);
  
  // Update canvas dimensions to match video
  videoCanvas.width = info.width;
  videoCanvas.height = info.height;
  
  statsText.textContent = `Video: ${info.width}x${info.height}, ${info.fps.toFixed(2)} FPS, ${info.duration.toFixed(2)}s`;
});

// Handle frame data from server
socket.on('frame', (data) => {
  // Update progress
  const progressPercent = Math.floor(data.progress * 100);
  progressBar.style.width = progressPercent + '%';
  progressBar.textContent = progressPercent + '%';
  
  // Update stats
  vehicleCount.textContent = data.vehicles;
  pedestrianCount.textContent = data.pedestrians;
  
  // Update risk level with appropriate CSS class
  riskLevel.textContent = data.riskLevel;
  riskLevel.className = 'metric-value risk-' + data.riskLevel.toLowerCase();
  
  // Update FPS
  fpsMetric.textContent = data.fps.toFixed(1);
  
  // Draw frame
  const img = new Image();
  img.onload = () => {
    // Clear canvas
    ctx.clearRect(0, 0, videoCanvas.width, videoCanvas.height);
    
    // Draw image
    ctx.drawImage(img, 0, 0, videoCanvas.width, videoCanvas.height);
  };
  img.src = data.dataUrl;
});

// Handle completion event
socket.on('processing-complete', (data) => {
  console.log('Processing complete:', data);
  
  // Update UI
  isProcessing = false;
  uploadBtn.disabled = false;
  uploadBtn.textContent = 'Upload & Analyze';
  
  statsText.textContent = `Processing complete. ${data.totalFrames} frames processed in ${data.processingTime.toFixed(2)}s.`;
});

// Handle errors from server
socket.on('error', (error) => {
  console.error('Server error:', error);
  alert('Error processing video: ' + error.message);
  
  // Reset UI
  isProcessing = false;
  uploadBtn.disabled = false;
  uploadBtn.textContent = 'Upload & Analyze';
});

// Send updated settings to the server
function updateSettings() {
  if (!isProcessing) return;
  
  const settings = {
    objectConfidence: parseFloat(objectConfidence.value),
    laneConfidence: parseFloat(laneConfidence.value),
    proximityThreshold: parseInt(proximityThreshold.value),
    detectObjects: detectObjects.checked,
    detectLanes: detectLanes.checked,
    assessRisk: assessRisk.checked
  };
  
  socket.emit('update-settings', settings);
}