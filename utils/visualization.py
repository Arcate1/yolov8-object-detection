"""
Visualization utilities for drawing detections and managing class colors
"""

import cv2
import numpy as np
import random

# Dictionary to store consistent colors for each class
class_colors = {}

def get_color_for_class(class_name, class_id=None):
    """
    Generate or retrieve a consistent color for a specific class
    
    Args:
        class_name (str): Name of the object class
        class_id (int, optional): Class ID for seeding
    
    Returns:
        tuple: BGR color tuple
    """
    if class_name not in class_colors:
        # Generate a deterministic color based on class name
        random.seed(hash(class_name) % 2**32)
        color = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))
        class_colors[class_name] = color
        random.seed()  # Reset random seed
    
    return class_colors[class_name]

def draw_detections(frame, results, conf_threshold=0.5):
    """
    Draw bounding boxes, labels, and confidence scores on the frame
    
    Args:
        frame (numpy.ndarray): Input image/video frame
        results: YOLO detection results
        conf_threshold (float): Minimum confidence threshold
    
    Returns:
        numpy.ndarray: Frame with detections drawn
        list: List of detected objects with their info
    """
    detected_objects = []
    
    # Get detection data
    boxes = results[0].boxes
    if boxes is not None and len(boxes) > 0:
        # Get boxes, confidence scores, and class IDs
        xyxy = boxes.xyxy.cpu().numpy() if hasattr(boxes, 'xyxy') else []
        conf = boxes.conf.cpu().numpy() if hasattr(boxes, 'conf') else []
        cls = boxes.cls.cpu().numpy() if hasattr(boxes, 'cls') else []
        
        # Get class names from the model
        class_names = results[0].names
        
        for i, (box, confidence, class_id) in enumerate(zip(xyxy, conf, cls)):
            if confidence >= conf_threshold:
                x1, y1, x2, y2 = map(int, box)
                class_name = class_names[int(class_id)]
                
                # Get color for this class
                color = get_color_for_class(class_name, class_id)
                
                # Draw bounding box
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                
                # Create label with class name and confidence
                label = f"{class_name}: {confidence:.2%}"
                
                # Calculate label size
                label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
                
                # Draw label background
                cv2.rectangle(frame, (x1, y1 - label_size[1] - 10), 
                            (x1 + label_size[0], y1), color, -1)
                
                # Draw label text
                cv2.putText(frame, label, (x1, y1 - 5), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                
                # Store detected object info
                detected_objects.append({
                    'class': class_name,
                    'confidence': float(confidence),
                    'bbox': (x1, y1, x2, y2)
                })
    
    return frame, detected_objects

def display_fps(frame, fps, position=(10, 30)):
    """
    Display FPS on the frame
    
    Args:
        frame (numpy.ndarray): Input frame
        fps (float): Frames per second
        position (tuple): Position to display FPS
    """
    cv2.putText(frame, f"FPS: {fps:.1f}", position, 
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

def display_object_count(frame, objects_count, position=(10, 60)):
    """
    Display total object count on the frame
    
    Args:
        frame (numpy.ndarray): Input frame
        objects_count (int): Number of detected objects
        position (tuple): Position to display count
    """
    cv2.putText(frame, f"Objects: {objects_count}", position, 
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)