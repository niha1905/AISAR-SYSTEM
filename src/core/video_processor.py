import cv2
import numpy as np

class VideoProcessor:
    """
    Handles video file processing, frame extraction, and basic image preprocessing.
    """
    
    def __init__(self, video_path):
        """
        Initialize the video processor with the path to a video file.
        
        Args:
            video_path (str): Path to the video file to process
        """
        self.video_path = video_path
        self.cap = cv2.VideoCapture(video_path)
        
        if not self.cap.isOpened():
            raise ValueError(f"Could not open video file: {video_path}")
        
        # Get video properties
        self.frame_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.frame_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Frame counter
        self.current_frame = 0
    
    def get_next_frame(self):
        """
        Read the next frame from the video.
        
        Returns:
            tuple: (success, frame) where success is a boolean indicating if the frame was read successfully
                   and frame is the actual frame data
        """
        success, frame = self.cap.read()
        
        if success:
            self.current_frame += 1
        
        return success, frame
    
    def get_frame_at_position(self, position):
        """
        Get a specific frame at the given position.
        
        Args:
            position (int): Frame number to retrieve
            
        Returns:
            tuple: (success, frame) where success is a boolean indicating if the frame was read successfully
                   and frame is the actual frame data
        """
        # Set the position
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, position)
        
        # Read the frame
        success, frame = self.cap.read()
        
        if success:
            self.current_frame = position + 1
        
        return success, frame
    
    def get_total_frames(self):
        """
        Get the total number of frames in the video.
        
        Returns:
            int: Total number of frames
        """
        return self.total_frames
    
    def get_fps(self):
        """
        Get the frames per second of the video.
        
        Returns:
            float: Frames per second
        """
        return self.fps
    
    def get_frame_dimensions(self):
        """
        Get the dimensions of the frames in the video.
        
        Returns:
            tuple: (width, height) of the frames
        """
        return (self.frame_width, self.frame_height)
    
    def preprocess_frame(self, frame):
        """
        Apply basic preprocessing to a frame.
        
        Args:
            frame (numpy.ndarray): The frame to preprocess
            
        Returns:
            numpy.ndarray: The preprocessed frame
        """
        # Convert to RGB if needed
        if len(frame.shape) == 2:  # Grayscale
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        
        # Apply basic noise reduction
        processed = cv2.GaussianBlur(frame, (5, 5), 0)
        
        return processed
    
    def release(self):
        """
        Release the video capture resources.
        """
        if self.cap is not None:
            self.cap.release()
    
    def __del__(self):
        """
        Destructor to ensure resources are released.
        """
        self.release()
