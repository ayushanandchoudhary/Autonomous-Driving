import yaml
import logging
from pathlib import Path
import torch
import cv2
import numpy as np

def load_config(config_path='configs/config.yaml'):
    """Load YAML configuration file"""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def setup_logging(log_dir='logs', name='self_driving'):
    """Setup logging configuration"""
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(f'{log_dir}/{name}.log'),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(name)

def preprocess_image(image, target_size=(640, 640)):
    """Preprocess image for model input"""
    if isinstance(image, str):
        image = cv2.imread(image)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, target_size)
    return image

def extract_depth_from_bbox(bbox, depth_map):
    """Extract median depth from bounding box region"""
    x1, y1, x2, y2 = map(int, bbox)
    depth_region = depth_map[y1:y2, x1:x2]
    return np.median(depth_region)

class VideoWriter:
    """Custom video writer for saving results"""
    def __init__(self, output_path, fps=20, frame_size=(1920, 1080)):
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        self.writer = cv2.VideoWriter(output_path, fourcc, fps, frame_size)
    
    def write(self, frame):
        self.writer.write(frame)
    
    def release(self):
        self.writer.release()
