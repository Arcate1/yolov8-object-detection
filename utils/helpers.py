"""
Helper functions for file handling and validation
"""

import os
from pathlib import Path

def create_output_directory(directory_path):
    """
    Create output directory if it doesn't exist
    
    Args:
        directory_path (str): Path to create
    """
    Path(directory_path).mkdir(parents=True, exist_ok=True)
    print(f"✓ Output directory ready: {directory_path}")

def validate_file_path(file_path, file_type="file"):
    """
    Validate if file exists and has correct extension
    
    Args:
        file_path (str): Path to validate
        file_type (str): Type of file (image/video)
    
    Returns:
        bool: True if valid, False otherwise
    """
    if not os.path.exists(file_path):
        print(f"✗ Error: {file_type.capitalize()} file not found: {file_path}")
        return False
    
    # Check file extensions
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
    video_extensions = ['.mp4', '.avi', '.mov', '.mkv', '.webm']
    
    ext = os.path.splitext(file_path)[1].lower()
    
    if file_type == "image" and ext not in image_extensions:
        print(f"✗ Error: Unsupported image format. Supported: {', '.join(image_extensions)}")
        return False
    elif file_type == "video" and ext not in video_extensions:
        print(f"✗ Error: Unsupported video format. Supported: {', '.join(video_extensions)}")
        return False
    
    return True

def get_file_name(file_path):
    """
    Extract filename without extension from file path
    
    Args:
        file_path (str): Full file path
    
    Returns:
        str: Filename without extension
    """
    return os.path.splitext(os.path.basename(file_path))[0]

def create_output_filename(input_path, output_dir, suffix="_detected"):
    """
    Create output filename based on input file
    
    Args:
        input_path (str): Input file path
        output_dir (str): Output directory
        suffix (str): Suffix to add to filename
    
    Returns:
        str: Output file path
    """
    file_name = get_file_name(input_path)
    ext = os.path.splitext(input_path)[1]
    output_path = os.path.join(output_dir, f"{file_name}{suffix}{ext}")
    return output_path