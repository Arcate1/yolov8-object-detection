"""
Main entry point for YOLOv8 Object Detection System
"""

import os
import sys
import argparse

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from detect_image import ImageDetector
from detect_video import VideoDetector
from utils.helpers import create_output_directory

def main():
    parser = argparse.ArgumentParser(description="YOLOv8 Object Detection System")
    parser.add_argument("--model", type=str, default="models/yolov8x.pt", 
                       help="Model path (default: yolov8x.pt for best accuracy)")
    parser.add_argument("--conf", type=float, default=0.15, 
                       help="Confidence threshold 0-1 (default: 0.15 for crowds)")
    parser.add_argument("--image", type=str, help="Path to image file")
    parser.add_argument("--video", type=str, help="Path to video file")
    parser.add_argument("--webcam", action="store_true", help="Use webcam")
    parser.add_argument("--batch", type=str, help="Folder path for batch processing")
    
    args = parser.parse_args()
    
    # Create directories
    for dir_name in ["models", "input/images", "input/videos", "output/images", "output/videos"]:
        create_output_directory(dir_name)
    
    # Process based on arguments
    if args.image:
        print(f"\n📸 Processing: {args.image}")
        detector = ImageDetector(args.model, args.conf)
        detector.detect_image(args.image, show_preview=True)
    
    elif args.video:
        print(f"\n🎬 Processing: {args.video}")
        detector = VideoDetector(args.model, args.conf)
        detector.process_video(args.video, show_preview=True, save_output=True)
    
    elif args.webcam:
        print("\n🎥 Webcam mode (press 'q' to quit)")
        detector = VideoDetector(args.model, args.conf)
        detector.realtime_webcam(args.conf)
    
    elif args.batch:
        print(f"\n🖼️ Batch processing: {args.batch}")
        detector = ImageDetector(args.model, args.conf)
        detector.batch_detect(args.batch)
    
    else:
        # Interactive menu
        while True:
            print("\n" + "="*50)
            print("YOLOv8 OBJECT DETECTION")
            print("="*50)
            print("1. Image")
            print("2. Video")
            print("3. Webcam")
            print("4. Batch images")
            print("5. Exit")
            print("="*50)
            
            choice = input("Choice (1-5): ").strip()
            
            if choice == '1':
                path = input("Image path: ").strip()
                if path:
                    detector = ImageDetector(args.model, args.conf)
                    detector.detect_image(path, show_preview=True)
            elif choice == '2':
                path = input("Video path: ").strip()
                if path:
                    detector = VideoDetector(args.model, args.conf)
                    detector.process_video(path, show_preview=True, save_output=True)
            elif choice == '3':
                detector = VideoDetector(args.model, args.conf)
                detector.realtime_webcam(args.conf)
            elif choice == '4':
                path = input("Folder path: ").strip()
                if path:
                    detector = ImageDetector(args.model, args.conf)
                    detector.batch_detect(path)
            elif choice == '5':
                print("Goodbye!")
                break

if __name__ == "__main__":
    main()