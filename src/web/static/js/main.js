/**
 * Main JavaScript file for the Video Analysis System
 */

document.addEventListener('DOMContentLoaded', function() {
    // Initialize tooltips, popovers, or other UI components here
    console.log('Video Analysis System initialized');

    // Handle any page-specific initialization
    const currentPath = window.location.pathname;
    
    if (currentPath === '/') {
        initializeHomePage();
    } else if (currentPath === '/analyze') {
        initializeAnalysisPage();
    }
});

/**
 * Initialize functionality specific to the home page
 */
function initializeHomePage() {
    const fileInput = document.getElementById('file-input');
    
    if (fileInput) {
        fileInput.addEventListener('change', function() {
            const fileName = this.files[0] ? this.files[0].name : 'No file selected';
            document.getElementById('file-name').textContent = fileName;
        });
    }
}

/**
 * Initialize functionality specific to the analysis page
 */
function initializeAnalysisPage() {
    // Elements that might exist on the analysis page
    const elements = {
        videoStream: document.getElementById('video-stream'),
        loadingIndicator: document.getElementById('loading-indicator'),
        progressFill: document.getElementById('progress-fill'),
        progressText: document.getElementById('progress-text'),
        settingsForm: document.getElementById('settings-form'),
        objectConfidenceSlider: document.getElementById('object-confidence'),
        objectConfidenceValue: document.getElementById('object-confidence-value'),
        laneConfidenceSlider: document.getElementById('lane-confidence'),
        laneConfidenceValue: document.getElementById('lane-confidence-value'),
        proximityThresholdSlider: document.getElementById('proximity-threshold'),
        proximityThresholdValue: document.getElementById('proximity-threshold-value'),
        vehicleCount: document.getElementById('vehicle-count'),
        pedestrianCount: document.getElementById('pedestrian-count'),
        riskLevelIndicator: document.getElementById('risk-level-indicator'),
        riskValue: document.getElementById('risk-value'),
        fpsValue: document.getElementById('fps-value')
    };

    // Skip if we're not on the analysis page
    if (!elements.videoStream) return;

    // Show loading indicator until video is loaded
    elements.videoStream.onload = function() {
        elements.loadingIndicator.style.display = 'none';
    };

    // Handle slider value updates
    if (elements.objectConfidenceSlider) {
        elements.objectConfidenceSlider.addEventListener('input', function() {
            elements.objectConfidenceValue.textContent = this.value;
        });
    }

    if (elements.laneConfidenceSlider) {
        elements.laneConfidenceSlider.addEventListener('input', function() {
            elements.laneConfidenceValue.textContent = this.value;
        });
    }

    if (elements.proximityThresholdSlider) {
        elements.proximityThresholdSlider.addEventListener('input', function() {
            elements.proximityThresholdValue.textContent = this.value;
        });
    }

    // Handle settings form submission
    if (elements.settingsForm) {
        elements.settingsForm.addEventListener('submit', function(e) {
            e.preventDefault();
            updateSettings(this);
        });
    }

    // Start polling for analysis results
    const resultsInterval = setInterval(fetchAnalysisResults, 1000);

    // Clean up interval if user navigates away
    window.addEventListener('beforeunload', function() {
        clearInterval(resultsInterval);
    });

    // Initial fetch of results
    fetchAnalysisResults();

    /**
     * Update settings via AJAX
     */
    function updateSettings(form) {
        const formData = new FormData(form);
        
        // Add checkbox values explicitly (they are only included if checked)
        if (!formData.has('detect_objects')) formData.append('detect_objects', 'off');
        if (!formData.has('detect_lanes')) formData.append('detect_lanes', 'off');
        if (!formData.has('assess_risk')) formData.append('assess_risk', 'off');
        
        fetch('/update_settings', {
            method: 'POST',
            body: formData
        })
        .then(response => response.json())
        .then(data => {
            console.log('Settings updated:', data);
            showNotification('Settings updated successfully');
        })
        .catch(error => {
            console.error('Error updating settings:', error);
            showNotification('Error updating settings', 'error');
        });
    }

    /**
     * Fetch and update analysis results
     */
    function fetchAnalysisResults() {
        fetch('/get_analysis_results')
            .then(response => response.json())
            .then(data => updateResultsUI(data))
            .catch(error => {
                console.error('Error fetching analysis results:', error);
            });
    }

    /**
     * Update UI with analysis results
     */
    function updateResultsUI(data) {
        // Update metrics
        if (elements.vehicleCount) {
            elements.vehicleCount.textContent = data.vehicle_count;
        }
        
        if (elements.pedestrianCount) {
            elements.pedestrianCount.textContent = data.pedestrian_count;
        }
        
        // Update risk level (scale from 0-10)
        if (elements.riskLevelIndicator && elements.riskValue) {
            const riskPercentage = (data.risk_level / 10) * 100;
            elements.riskLevelIndicator.style.height = riskPercentage + '%';
            elements.riskValue.textContent = data.risk_level.toFixed(1) + '/10';
            
            // Update risk color
            if (data.risk_level > 6.5) {
                elements.riskLevelIndicator.style.backgroundColor = '#f44336'; // Red
            } else if (data.risk_level > 3.5) {
                elements.riskLevelIndicator.style.backgroundColor = '#ff9800'; // Orange
            } else {
                elements.riskLevelIndicator.style.backgroundColor = '#4caf50'; // Green
            }
        }
        
        // Update FPS
        if (elements.fpsValue) {
            elements.fpsValue.textContent = data.fps.toFixed(1);
        }
        
        // Update progress
        if (elements.progressFill && elements.progressText && data.total_frames > 0) {
            const progress = (data.frame_count / data.total_frames) * 100;
            elements.progressFill.style.width = progress + '%';
            elements.progressText.textContent = Math.round(progress) + '%';
        }
    }
}

/**
 * Show a notification message to the user
 */
function showNotification(message, type = 'success') {
    // Check if notification container exists, create if not
    let notificationContainer = document.getElementById('notification-container');
    
    if (!notificationContainer) {
        notificationContainer = document.createElement('div');
        notificationContainer.id = 'notification-container';
        notificationContainer.style.position = 'fixed';
        notificationContainer.style.top = '20px';
        notificationContainer.style.right = '20px';
        notificationContainer.style.zIndex = '9999';
        document.body.appendChild(notificationContainer);
    }
    
    // Create notification element
    const notification = document.createElement('div');
    notification.className = `notification ${type}`;
    notification.textContent = message;
    
    // Style the notification
    notification.style.backgroundColor = type === 'success' ? '#4caf50' : '#f44336';
    notification.style.color = 'white';
    notification.style.padding = '12px 20px';
    notification.style.marginBottom = '10px';
    notification.style.borderRadius = '4px';
    notification.style.boxShadow = '0 2px 5px rgba(0, 0, 0, 0.2)';
    notification.style.minWidth = '200px';
    notification.style.position = 'relative';
    
    // Add to container
    notificationContainer.appendChild(notification);
    
    // Remove after 3 seconds
    setTimeout(() => {
        notification.style.opacity = '0';
        notification.style.transition = 'opacity 0.5s';
        
        setTimeout(() => {
            notificationContainer.removeChild(notification);
            
            // Remove container if empty
            if (notificationContainer.children.length === 0) {
                document.body.removeChild(notificationContainer);
            }
        }, 500);
    }, 3000);
}