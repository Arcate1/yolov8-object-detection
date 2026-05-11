"""
Video detection module using YOLOv8 with real-time preview
"""

import cv2
import time
import os
from ultralytics import YOLO
from utils.visualization import draw_detections, display_fps, display_object_count
from utils.helpers import validate_file_path, create_output_filename, create_output_directory

class VideoDetector:
    """
    Class for detecting objects in videos using YOLOv8
    """
    
    def __init__(self, model_path, conf_threshold=0.5, use_webcam=False):
        """
        Initialize video detector
        
        Args:
            model_path (str): Path to YOLO model
            conf_threshold (float): Confidence threshold for detections
            use_webcam (bool): Whether to use webcam instead of video file
        """
        self.model_path = model_path
        self.conf_threshold = conf_threshold
        self.use_webcam = use_webcam
        self.model = None
        self.load_model()
    
    def load_model(self):
        """
        Load YOLOv8 model
        """
        try:
            self.model = YOLO(self.model_path)
            print(f"✓ YOLOv8 model loaded successfully from {self.model_path}")
        except Exception as e:
            print(f"✗ Error loading model: {str(e)}")
            raise
    
    def process_video(self, video_path=None, output_path=None, show_preview=True, 
                     save_output=True, webcam_id=0):
        """
        Process video for object detection
        
        Args:
            video_path (str): Path to input video file
            output_path (str): Path to save output video
            show_preview (bool): Whether to show real-time preview
            save_output (bool): Whether to save output video
            webcam_id (int): Webcam device ID (for webcam mode)
        
        Returns:
            dict: Detection statistics
        """
        # Open video capture
        if self.use_webcam:
            print(f"🎥 Opening webcam (ID: {webcam_id})...")
            cap = cv2.VideoCapture(webcam_id)
            if not cap.isOpened():
                print(f"✗ Error: Could not open webcam (ID: {webcam_id})")
                return None
            source_name = "Webcam"
        else:
            # Validate input file
            if not validate_file_path(video_path, "video"):
                return None
            
            cap = cv2.VideoCapture(video_path)
            source_name = os.path.basename(video_path)
        
        # Get video properties
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if not self.use_webcam else -1
        
        print(f"\n📹 Video Information:")
        print(f"   Source: {source_name}")
        print(f"   Resolution: {width}x{height}")
        print(f"   FPS: {fps:.2f}")
        if total_frames > 0:
            print(f"   Total frames: {total_frames}")
        
        # Setup video writer for saving output
        video_writer = None
        if save_output and not self.use_webcam:
            if output_path is None:
                output_dir = "output/videos"
                create_output_directory(output_dir)
                output_path = create_output_filename(video_path, output_dir, "_detected")
            
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            video_writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
            print(f"✓ Output will be saved to: {output_path}")
        elif save_output and self.use_webcam:
            print("⚠️ Saving webcam output is disabled for real-time preview")
        
        # Processing variables
        frame_count = 0
        processed_frames = 0
        start_time = time.time()
        fps_display = 0
        all_detections = []
        
        print("\n🔍 Starting object detection...")
        print("Controls:")
        print("  - Press 'q' or 'ESC' to quit")
        print("  - Press 's' to save current frame")
        print("  - Press 'p' to pause/resume")
        
        pause = False
        
        while True:
            if not pause:
                ret, frame = cap.read()
                if not ret:
                    if self.use_webcam:
                        print("Webcam disconnected")
                    else:
                        print("End of video")
                    break
                
                frame_count += 1
                
                # Perform detection on frame
                results = self.model(frame, conf=self.conf_threshold, verbose=False)
                
                # Draw detections
                annotated_frame, detected_objects = draw_detections(frame, results, self.conf_threshold)
                
                # Calculate and display FPS
                elapsed_time = time.time() - start_time
                if elapsed_time > 0:
                    fps_display = processed_frames / elapsed_time
                
                display_fps(annotated_frame, fps_display)
                display_object_count(annotated_frame, len(detected_objects))
                
                # Store detection data
                all_detections.append({
                    'frame': frame_count,
                    'objects': detected_objects,
                    'count': len(detected_objects)
                })
                
                # Save frame if needed
                if video_writer is not None:
                    video_writer.write(annotated_frame)
                
                processed_frames += 1
                
                # Progress update
                if total_frames > 0 and frame_count % 30 == 0:
                    progress = (frame_count / total_frames) * 100
                    print(f"   Progress: {progress:.1f}% ({frame_count}/{total_frames} frames)", end='\r')
            
            # Show preview
            if show_preview:
                # Resize preview for better display if needed
                preview_frame = annotated_frame if not pause else frame
                if preview_frame.shape[1] > 1280:
                    scale = 1280 / preview_frame.shape[1]
                    new_width = int(preview_frame.shape[1] * scale)
                    new_height = int(preview_frame.shape[0] * scale)
                    preview_frame = cv2.resize(preview_frame, (new_width, new_height))
                
                cv2.imshow('YOLOv8 Object Detection - Press q to quit', preview_frame)
                
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q') or key == 27:  # q or ESC
                    print("\n\n⏹️ Detection stopped by user")
                    break
                elif key == ord('s'):  # Save screenshot
                    screenshot_path = f"screenshot_frame_{frame_count}.jpg"
                    cv2.imwrite(screenshot_path, annotated_frame)
                    print(f"\n📸 Screenshot saved: {screenshot_path}")
                elif key == ord('p'):  # Pause/Resume
                    pause = not pause
                    print("\n⏸️ Paused" if pause else "▶️ Resumed")
        
        # Cleanup
        cap.release()
        if video_writer is not None:
            video_writer.release()
        cv2.destroyAllWindows()
        
        # Calculate statistics
        total_time = time.time() - start_time
        avg_fps = processed_frames / total_time if total_time > 0 else 0
        total_objects = sum(d['count'] for d in all_detections)
        avg_objects_per_frame = total_objects / processed_frames if processed_frames > 0 else 0
        
        # Display summary
        print(f"\n\n📊 Detection Summary:")
        print(f"   Processed frames: {processed_frames}")
        print(f"   Total objects detected: {total_objects}")
        print(f"   Average objects per frame: {avg_objects_per_frame:.2f}")
        print(f"   Processing time: {total_time:.2f} seconds")
        print(f"   Average FPS: {avg_fps:.2f}")
        
        if save_output and video_writer is not None and not self.use_webcam:
            print(f"✓ Output video saved to: {output_path}")
        
        return {
            'source': source_name,
            'total_frames': processed_frames,
            'total_objects': total_objects,
            'avg_objects_per_frame': avg_objects_per_frame,
            'processing_time': total_time,
            'avg_fps': avg_fps,
            'output_path': output_path if save_output else None
        }
    
    def realtime_webcam(self, conf_threshold=0.5):
        """
        Simplified webcam detection for real-time use
        
        Args:
            conf_threshold (float): Confidence threshold
        """
        self.conf_threshold = conf_threshold
        self.use_webcam = True
        return self.process_video(show_preview=True, save_output=False)