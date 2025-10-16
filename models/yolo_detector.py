"""
YOLOv8 License Plate Detector
Wrapper for YOLOv8 model for license plate detection
"""

import torch
import cv2
import numpy as np
from typing import List, Dict, Tuple, Optional
from pathlib import Path
import yaml

try:
    from ultralytics import YOLO
    ULTRALYTICS_AVAILABLE = True
except ImportError:
    ULTRALYTICS_AVAILABLE = False
    print("Warning: ultralytics not available. YOLO detection will not work on this platform.")

class YOLODetector:
    """
    YOLOv8-based license plate detector
    """
    
    def __init__(self, model_path: Optional[str] = None, device: Optional[str] = None):
        """
        Initialize YOLOv8 detector
        
        Args:
            model_path: Path to trained YOLO model weights
            device: Device to run inference on ('cpu', 'cuda', or 'mps')
        """
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = None
        self.model_path = model_path
        
        if not ULTRALYTICS_AVAILABLE:
            print("YOLO detector initialization skipped - ultralytics not available")
            return
        
        if model_path and Path(model_path).exists():
            self.load_model(model_path)
        else:
            # Initialize with pre-trained YOLO model for transfer learning
            self.model = YOLO('yolov8n.pt')  # nano version for faster training
    
    def load_model(self, model_path: str):
        """
        Load trained YOLO model
        
        Args:
            model_path: Path to model weights file
        """
        if not ULTRALYTICS_AVAILABLE:
            print("Cannot load YOLO model - ultralytics not available")
            return
            
        try:
            self.model = YOLO(model_path)
            self.model_path = model_path
            print(f"Loaded YOLO model from {model_path}")
        except Exception as e:
            print(f"Error loading model: {str(e)}")
            # Fallback to pre-trained model
            self.model = YOLO('yolov8n.pt')
    
    def create_dataset_yaml(self, data_dir: str, output_path: str = "./dataset.yaml") -> str:
        """
        Create YOLO dataset configuration file
        
        Args:
            data_dir: Path to processed dataset directory
            output_path: Path to save the YAML configuration
            
        Returns:
            Path to created YAML file
        """
        config = {
            'path': data_dir,
            'train': 'images/train',
            'val': 'images/val',
            'nc': 1,  # Number of classes
            'names': ['license_plate']
        }
        
        with open(output_path, 'w') as f:
            yaml.dump(config, f, default_flow_style=False)
        
        return output_path
    
    def train(self, data_yaml: str, epochs: int = 100, imgsz: int = 640, batch: int = 16, 
              lr0: float = 0.01, patience: int = 50, save_dir: str = "./runs/detect",
              progress_callback=None) -> Dict:
        """
        Train YOLO model
        
        Args:
            data_yaml: Path to dataset YAML configuration
            epochs: Number of training epochs
            imgsz: Input image size
            batch: Batch size
            lr0: Initial learning rate
            patience: Early stopping patience
            save_dir: Directory to save training results
            progress_callback: Callback function for training progress
            
        Returns:
            Training results dictionary
        """
        try:
            # Configure training parameters
            train_args = {
                'data': data_yaml,
                'epochs': epochs,
                'imgsz': imgsz,
                'batch': batch,
                'lr0': lr0,
                'patience': patience,
                'save': True,
                'plots': True,
                'device': self.device,
                'project': save_dir,
                'name': 'license_plate_detection'
            }
            
            # Train the model
            results = self.model.train(**train_args)
            
            # Update model path to best weights
            self.model_path = results.save_dir / 'weights' / 'best.pt'
            
            return {
                'success': True,
                'results': results,
                'best_model_path': str(self.model_path),
                'save_dir': str(results.save_dir)
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': str(e)
            }
    
    def predict(self, image: np.ndarray, conf: float = 0.5, iou: float = 0.45, 
                max_det: int = 1000, imgsz: int = 640) -> List[Dict]:
        """
        Detect license plates in image
        
        Args:
            image: Input image as numpy array
            conf: Confidence threshold
            iou: IoU threshold for NMS
            max_det: Maximum number of detections
            imgsz: Input image size for inference
            
        Returns:
            List of detection dictionaries
        """
        if self.model is None:
            raise ValueError("Model not loaded")
        
        try:
            # Run inference
            results = self.model(
                image,
                conf=conf,
                iou=iou,
                max_det=max_det,
                imgsz=imgsz,
                device=self.device
            )
            
            detections = []
            
            # Process results
            for result in results:
                boxes = result.boxes
                if boxes is not None:
                    for box in boxes:
                        # Extract box coordinates
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        confidence = float(box.conf[0].cpu().numpy())
                        class_id = int(box.cls[0].cpu().numpy())
                        
                        detection = {
                            'bbox': [int(x1), int(y1), int(x2), int(y2)],
                            'confidence': confidence,
                            'class_id': class_id,
                            'class_name': 'license_plate'
                        }
                        
                        detections.append(detection)
            
            return detections
            
        except Exception as e:
            print(f"Error during prediction: {str(e)}")
            return []
    
    def extract_license_plates(self, image: np.ndarray, detections: List[Dict]) -> List[Dict]:
        """
        Extract license plate regions from image
        
        Args:
            image: Input image
            detections: List of detection results
            
        Returns:
            List of dictionaries with cropped license plate images
        """
        plates = []
        
        for detection in detections:
            try:
                x1, y1, x2, y2 = detection['bbox']
                
                # Ensure coordinates are within image bounds
                h, w = image.shape[:2]
                x1 = max(0, min(x1, w))
                y1 = max(0, min(y1, h))
                x2 = max(0, min(x2, w))
                y2 = max(0, min(y2, h))
                
                if x2 > x1 and y2 > y1:
                    # Crop license plate region
                    plate_img = image[y1:y2, x1:x2]
                    
                    if plate_img.size > 0:
                        plates.append({
                            'image': plate_img,
                            'bbox': [x1, y1, x2, y2],
                            'confidence': detection['confidence']
                        })
                        
            except Exception as e:
                print(f"Error extracting license plate: {str(e)}")
                continue
        
        return plates
    
    def evaluate(self, data_yaml: str, imgsz: int = 640) -> Dict:
        """
        Evaluate model performance
        
        Args:
            data_yaml: Path to dataset YAML configuration
            imgsz: Input image size for evaluation
            
        Returns:
            Evaluation metrics dictionary
        """
        if self.model is None:
            raise ValueError("Model not loaded")
        
        try:
            # Run validation
            results = self.model.val(
                data=data_yaml,
                imgsz=imgsz,
                device=self.device,
                plots=True
            )
            
            # Extract metrics
            metrics = {
                'map_50': float(results.box.map50),
                'map_50_95': float(results.box.map),
                'precision': float(results.box.mp),
                'recall': float(results.box.mr),
                'f1_score': 2 * (results.box.mp * results.box.mr) / (results.box.mp + results.box.mr + 1e-8)
            }
            
            return metrics
            
        except Exception as e:
            print(f"Error during evaluation: {str(e)}")
            return {}
    
    def export_model(self, format: str = 'onnx', output_path: Optional[str] = None) -> str:
        """
        Export model to different formats
        
        Args:
            format: Export format ('onnx', 'torchscript', 'coreml', etc.)
            output_path: Output path for exported model
            
        Returns:
            Path to exported model
        """
        if self.model is None:
            raise ValueError("Model not loaded")
        
        try:
            exported_path = self.model.export(format=format, name=output_path)
            return str(exported_path)
        except Exception as e:
            print(f"Error exporting model: {str(e)}")
            return ""
    
    def get_model_info(self) -> Dict:
        """
        Get model information and statistics
        
        Returns:
            Dictionary containing model information
        """
        if self.model is None:
            return {'error': 'Model not loaded'}
        
        try:
            info = {
                'model_path': self.model_path,
                'device': self.device,
                'model_type': 'YOLOv8',
                'num_parameters': sum(p.numel() for p in self.model.model.parameters()),
                'num_classes': len(self.model.names) if hasattr(self.model, 'names') else 1,
                'class_names': list(self.model.names.values()) if hasattr(self.model, 'names') else ['license_plate']
            }
            return info
        except Exception as e:
            return {'error': str(e)}
