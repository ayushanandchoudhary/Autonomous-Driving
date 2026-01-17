import ultralytics from YOLO
import cv2
import numpy as np
from pathlib import Path 


class YoloDetector:
    def __init__(self , model_path= 'yolov10n.pt',conf = 0.25, iou = 0.25 , device = cpu):
        self.model = YOLO (model_path)
        self.conf = conf
        self.iou = iou
        self.device = device

    def detect(self , frame):
        """
        Detect vehicles in frame
        
        Args:
            frame: numpy array (H, W, 3)
            
        Returns:
            detections: list of dicts with keys:
                - bbox: [x1, y1, x2, y2]
                - class: int
                - class_name: str
                - confidence: float
        """
        results = self.model.predict(frame , conf = self.conf , iou = self.iou , device = self.device, verbose = False)[0]
        detections = []
        for box in results.boxes:
            detections.append({
                'bbox' : box..xyxy[0].cpu().numpy(),
                'class' : int(box.cls[0]),
                'class_name' : results.names[int(box.cls[0])],
                'confidence' : float(box.conf[0])
            })
        
        return detections

    def draw_detections(self, frame, detections):
         """Draw bounding boxes on frame"""
         annotated = frame.copy()
         for det in detections:
            x1 , y1 , x2 , y2 = map(int , det['bbox'])
            label = f"{det['class_name']}{det['confidence']:.2f}"
            cv2.rectangle(annotated , (x1 , y1) , (x2 , y2), (0 , 255, 0) , 2)
            cv2.putText(annotated , label , (x1, y1-10), cv2.FONT_HESHEY_SIMPLEX, 0.5, (0 , 255, 0), 2)
        return annotated

if __name__ == "__main__":
    detector = YOLODetector()

