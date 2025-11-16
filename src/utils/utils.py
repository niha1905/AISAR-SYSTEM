import cv2
import numpy as np
import time
import os

def get_model_path(model_name):
    """
    Utility function to get the path for model files, handling various locations.
    
    Args:
        model_name (str): Name of the model file
        
    Returns:
        str: Path to the model file or None if not found
    """
    # List of possible directories where models might be stored
    possible_dirs = [
        '.',
        './models',
        '/models',
        os.path.expanduser('~') + '/models'
    ]
    
    # Check each directory
    for directory in possible_dirs:
        path = os.path.join(directory, model_name)
        if os.path.exists(path):
            return path
    
    # If not found, return None
    return None

def resize_frame(frame, width=None, height=None):
    """
    Resize a frame to the given dimensions while preserving aspect ratio.
    
    Args:
        frame (numpy.ndarray): The frame to resize
        width (int): Target width (or None to calculate from height)
        height (int): Target height (or None to calculate from width)
        
    Returns:
        numpy.ndarray: Resized frame
    """
    if width is None and height is None:
        return frame
    
    h, w = frame.shape[:2]
    
    if width is None:
        # Calculate width to maintain aspect ratio
        aspect = w / h
        width = int(height * aspect)
    elif height is None:
        # Calculate height to maintain aspect ratio
        aspect = h / w
        height = int(width * aspect)
    
    # Resize
    return cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)

def calculate_fps(prev_time):
    """
    Calculate frames per second.
    
    Args:
        prev_time (float): Previous time in seconds
        
    Returns:
        tuple: (fps, current_time) - fps value and new current time
    """
    current_time = time.time()
    fps = 1 / (current_time - prev_time)
    return fps, current_time

def put_fps_on_frame(frame, fps):
    """
    Add FPS counter to frame.
    
    Args:
        frame (numpy.ndarray): The frame to modify
        fps (float): FPS value to display
        
    Returns:
        numpy.ndarray: Frame with FPS counter
    """
    fps_text = f"FPS: {fps:.1f}"
    cv2.putText(
        frame, 
        fps_text, 
        (10, frame.shape[0] - 10), 
        cv2.FONT_HERSHEY_SIMPLEX, 
        0.5, 
        (0, 255, 0), 
        1
    )
    return frame

def clip_bounding_box(bbox, frame_shape):
    """
    Clip bounding box coordinates to ensure they're within frame boundaries.
    
    Args:
        bbox (tuple): (x, y, w, h) bounding box
        frame_shape (tuple): (height, width, channels) frame shape
        
    Returns:
        tuple: Clipped (x, y, w, h) bounding box
    """
    x, y, w, h = bbox
    height, width = frame_shape[:2]
    
    # Clip coordinates
    x = max(0, min(x, width - 1))
    y = max(0, min(y, height - 1))
    
    # Clip width and height
    w = min(width - x, w)
    h = min(height - y, h)
    
    return (x, y, w, h)

def draw_text_with_background(frame, text, position, font_scale=0.5, color=(255, 255, 255), thickness=1):
    """
    Draw text with a background for better visibility.
    
    Args:
        frame (numpy.ndarray): The frame to draw on
        text (str): Text to display
        position (tuple): (x, y) position
        font_scale (float): Font scale
        color (tuple): BGR color tuple
        thickness (int): Line thickness
        
    Returns:
        numpy.ndarray: Frame with text
    """
    font = cv2.FONT_HERSHEY_SIMPLEX
    
    # Get text size
    (text_width, text_height), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    
    # Calculate background rectangle dimensions
    rect_x = position[0]
    rect_y = position[1] - text_height - baseline
    rect_width = text_width + 10
    rect_height = text_height + baseline + 10
    
    # Draw background rectangle
    cv2.rectangle(
        frame,
        (rect_x, rect_y),
        (rect_x + rect_width, rect_y + rect_height),
        (0, 0, 0),
        -1
    )
    
    # Draw text
    cv2.putText(
        frame,
        text,
        (position[0] + 5, position[1] - 5),
        font,
        font_scale,
        color,
        thickness
    )
    
    return frame
