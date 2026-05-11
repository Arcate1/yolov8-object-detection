"""
Image detection module using YOLOv8 - High Accuracy Version
"""

import cv2
import os
import numpy as np
from ultralytics import YOLO
from utils.visualization import draw_detections
from utils.helpers import validate_file_path, create_output_filename, create_output_directory

class ImageDetector:
    """
    Class for detecting objects in static images using YOLOv8
    """
    
    def __init__(self, model_path="models/yolov8x.pt", conf_threshold=0.15):
        """
        Initialize image detector with high accuracy defaults
        """
        self.model_path = model_path
        self.conf_threshold = conf_threshold
        self.model = None
        self.load_model()
    
    def load_model(self):
        """Load YOLOv8 model"""
        try:
            if not os.path.exists(self.model_path):
                print(f"Downloading model {self.model_path}...")
            self.model = YOLO(self.model_path)
            print(f"✓ Model loaded: {os.path.basename(self.model_path)}")
        except Exception as e:
            print(f"✗ Error: {str(e)}")
            raise
    
    def detect_image(self, image_path, output_path=None, show_preview=True):
        """Detect objects in a single image with high accuracy"""
        if not validate_file_path(image_path, "image"):
            return None
        
        # Read image
        image = cv2.imread(image_path)
        if image is None:
            print(f"✗ Error: Could not read image")
            return None
        
        print(f"✓ Image: {image.shape[1]}x{image.shape[0]}")
        print(f"🔍 Detecting objects (threshold: {self.conf_threshold:.0%})...")
        
        # Run detection with optimized parameters
        results = self.model(
            image, 
            conf=self.conf_threshold, 
            iou=0.3,           # Lower IOU for crowded scenes
            augment=True,      # Enable augmentation for better accuracy
            max_det=500        # Maximum detections
        )
        
        # Draw detections
        annotated_image, detected_objects = draw_detections(image.copy(), results, self.conf_threshold)
        
        # Count people specifically
        people_count = sum(1 for obj in detected_objects if obj['class'] == 'person')
        
        # Display results
        print(f"\n📊 RESULTS:")
        print(f"   Total objects: {len(detected_objects)}")
        print(f"   People: {people_count}")
        
        if detected_objects:
            # Show top objects
            obj_counts = {}
            for obj in detected_objects:
                obj_counts[obj['class']] = obj_counts.get(obj['class'], 0) + 1
            print(f"   Detection breakdown:")
            for obj, count in sorted(obj_counts.items(), key=lambda x: x[1], reverse=True)[:5]:
                print(f"     - {obj}: {count}")
        
        # Add statistics overlay
        cv2.putText(annotated_image, f"People: {people_count}", (10, 90), 
                   cv2.FONT_HERSHEY_DUPLEX, 0.7, (0, 255, 0), 2)
        
        # Save output
        if output_path is None:
            output_dir = "output/images"
            create_output_directory(output_dir)
            output_path = create_output_filename(image_path, output_dir)
        
        cv2.imwrite(output_path, annotated_image)
        print(f"\n✓ Saved: {output_path}")
        
        # Show preview
        if show_preview:
            self.show_preview(annotated_image, f"Detection - {people_count} people")
        
        return {
            'image_path': image_path,
            'output_path': output_path,
            'detected_objects': detected_objects,
            'total_objects': len(detected_objects),
            'people_count': people_count
        }
    
    def show_preview(self, image, window_name="Detection"):
        """Display image preview"""
        height, width = image.shape[:2]
        if width > 1200:
            scale = 1200 / width
            new_width = int(width * scale)
            new_height = int(height * scale)
            image = cv2.resize(image, (new_width, new_height))
        
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.imshow(window_name, image)
        print("\nPress any key to close...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    
    def batch_detect(self, image_folder, output_folder=None):
        """Process multiple images"""
        if not os.path.exists(image_folder):
            print(f"✗ Folder not found: {image_folder}")
            return []
        
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
        image_files = [f for f in os.listdir(image_folder) 
                      if os.path.splitext(f)[1].lower() in image_extensions]
        
        if not image_files:
            print(f"✗ No images found")
            return []
        
        print(f"\n📁 Found {len(image_files)} images")
        
        if output_folder is None:
            output_folder = "output/images/batch"
        create_output_directory(output_folder)
        
        results = []
        for i, image_file in enumerate(image_files, 1):
            print(f"\n🖼️ [{i}/{len(image_files)}] {image_file}")
            image_path = os.path.join(image_folder, image_file)
            output_path = os.path.join(output_folder, f"detected_{image_file}")
            result = self.detect_image(image_path, output_path, show_preview=False)
            if result:
                results.append(result)
        
        print(f"\n✅ Batch complete: {len(results)} images")
        return results