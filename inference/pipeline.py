"""
End-to-end License Plate Recognition Pipeline
Combines YOLOv8 detection with CRNN OCR for complete ALPR solution
"""

import cv2
import numpy as np
from typing import List, Dict, Optional, Tuple
import torch
from pathlib import Path
import time

from models.yolo_detector import YOLODetector
from models.crnn_ocr import CRNNOCR
from config.settings import Config

class LicensePlateRecognitionPipeline:
    """
    End-to-end pipeline for license plate recognition
    Combines detection and OCR for complete ALPR functionality
    """
    
    def __init__(self, config: Config):
        """
        Initialize the recognition pipeline
        
        Args:
            config: Configuration object
        """
        self.config = config
        self.detector = None
        self.ocr_model = None
        self.models_loaded = False
        
        # Performance metrics
        self.inference_times = []
        self.detection_stats = {'total_detections': 0, 'successful_ocr': 0}
    
    def load_models(self):
        """
        Load both detection and OCR models
        """
        try:
            print("Loading license plate detection model...")
            
            # Initialize and load YOLO detector
            self.detector = YOLODetector(
                model_path=self.config.yolo_model_path,
                device=self.config.device
            )
            
            print("Loading license plate OCR model...")
            
            # Initialize and load CRNN OCR model
            self.ocr_model = CRNNOCR(
                img_height=self.config.crnn_img_height,
                img_width=self.config.crnn_img_width,
                device=self.config.device
            )
            
            # Load trained CRNN model
            if Path(self.config.crnn_model_path).exists():
                self.ocr_model.load_model(self.config.crnn_model_path)
            else:
                print(f"Warning: CRNN model not found at {self.config.crnn_model_path}")
                # Build a new model (will need training)
                self.ocr_model.build_model()
            
            self.models_loaded = True
            print("Models loaded successfully!")
            
        except Exception as e:
            print(f"Error loading models: {str(e)}")
            self.models_loaded = False
            raise
    
    def preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """
        Preprocess input image for better detection/recognition
        
        Args:
            image: Input image
            
        Returns:
            Preprocessed image
        """
        # Ensure image is in BGR format
        if len(image.shape) == 3 and image.shape[2] == 3:
            # Convert RGB to BGR if needed (OpenCV uses BGR)
            if self._is_rgb_image(image):
                image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        
        # Basic image enhancement
        # Contrast and brightness adjustment
        enhanced = cv2.convertScaleAbs(image, alpha=1.1, beta=10)
        
        # Gaussian blur to reduce noise
        denoised = cv2.GaussianBlur(enhanced, (3, 3), 0)
        
        return denoised
    
    def _is_rgb_image(self, image: np.ndarray) -> bool:
        """
        Simple heuristic to check if image is RGB instead of BGR
        """
        # This is a basic check - in practice, you might need more sophisticated detection
        # For now, assume images are BGR (OpenCV default)
        return False
    
    def detect_license_plates(self, image: np.ndarray, 
                            detection_conf: float = 0.5,
                            iou_threshold: float = 0.45,
                            max_detections: int = 10) -> List[Dict]:
        """
        Detect license plates in image
        
        Args:
            image: Input image
            detection_conf: Detection confidence threshold
            iou_threshold: IoU threshold for NMS
            max_detections: Maximum number of detections
            
        Returns:
            List of detection results
        """
        if not self.models_loaded or self.detector is None:
            raise ValueError("Detection model not loaded")
        
        try:
            # Preprocess image
            processed_image = self.preprocess_image(image)
            
            # Run detection
            detections = self.detector.predict(
                processed_image,
                conf=detection_conf,
                iou=iou_threshold,
                max_det=max_detections
            )
            
            # Extract license plate regions
            plates = self.detector.extract_license_plates(processed_image, detections)
            
            return plates
            
        except Exception as e:
            print(f"Error during license plate detection: {str(e)}")
            return []
    
    def recognize_text(self, plate_images: List[np.ndarray]) -> List[Dict]:
        """
        Recognize text from license plate images
        
        Args:
            plate_images: List of cropped license plate images
            
        Returns:
            List of OCR results
        """
        if not self.models_loaded or self.ocr_model is None:
            raise ValueError("OCR model not loaded")
        
        if not plate_images:
            return []
        
        try:
            # Preprocess plates for OCR
            processed_plates = []
            for plate_img in plate_images:
                # Resize to standard OCR input size
                resized = cv2.resize(plate_img, (self.config.crnn_img_width, self.config.crnn_img_height))
                
                # Additional OCR-specific preprocessing
                # Convert to grayscale and back to ensure consistency
                gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
                enhanced = cv2.equalizeHist(gray)  # Histogram equalization
                rgb_enhanced = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB)
                
                processed_plates.append(rgb_enhanced)
            
            # Run OCR prediction
            ocr_results = self.ocr_model.predict(processed_plates, return_confidence=True)
            
            return ocr_results
            
        except Exception as e:
            print(f"Error during text recognition: {str(e)}")
            return [{'text': '', 'confidence': 0.0} for _ in plate_images]
    
    def predict(self, image: np.ndarray,
                detection_conf: float = 0.5,
                iou_threshold: float = 0.45,
                max_detections: int = 10,
                min_plate_width: int = 50,
                min_plate_height: int = 20) -> Dict:
        """
        Complete end-to-end license plate recognition
        
        Args:
            image: Input image
            detection_conf: Detection confidence threshold
            iou_threshold: IoU threshold for NMS
            max_detections: Maximum number of detections
            min_plate_width: Minimum plate width for filtering
            min_plate_height: Minimum plate height for filtering
            
        Returns:
            Dictionary with complete recognition results
        """
        start_time = time.time()
        
        results = {
            'detections': [],
            'processing_time': 0.0,
            'detection_time': 0.0,
            'ocr_time': 0.0,
            'image_shape': image.shape,
            'success': False
        }
        
        try:
            # Step 1: Detect license plates
            detection_start = time.time()
            plate_detections = self.detect_license_plates(
                image, detection_conf, iou_threshold, max_detections
            )
            detection_time = time.time() - detection_start
            results['detection_time'] = detection_time
            
            if not plate_detections:
                results['processing_time'] = time.time() - start_time
                return results
            
            # Filter detections by size
            filtered_detections = []
            for detection in plate_detections:
                bbox = detection['bbox']
                width = bbox[2] - bbox[0]
                height = bbox[3] - bbox[1]
                
                if width >= min_plate_width and height >= min_plate_height:
                    filtered_detections.append(detection)
            
            if not filtered_detections:
                results['processing_time'] = time.time() - start_time
                return results
            
            # Step 2: Extract plate images for OCR
            plate_images = [detection['image'] for detection in filtered_detections]
            
            # Step 3: Recognize text
            ocr_start = time.time()
            ocr_results = self.recognize_text(plate_images)
            ocr_time = time.time() - ocr_start
            results['ocr_time'] = ocr_time
            
            # Step 4: Combine results
            combined_results = []
            for i, (detection, ocr_result) in enumerate(zip(filtered_detections, ocr_results)):
                # Filter out results with very low confidence or empty text
                if ocr_result['text'] and ocr_result['confidence'] > 0.1:
                    combined_result = {
                        'bbox': detection['bbox'],
                        'detection_conf': detection['confidence'],
                        'text': ocr_result['text'],
                        'ocr_conf': ocr_result['confidence'],
                        'cropped_image': detection['image'],
                        'plate_id': i
                    }
                    combined_results.append(combined_result)
                    self.detection_stats['successful_ocr'] += 1
                
                self.detection_stats['total_detections'] += 1
            
            results['detections'] = combined_results
            results['success'] = len(combined_results) > 0
            
        except Exception as e:
            print(f"Error during complete prediction: {str(e)}")
            results['error'] = str(e)
        
        # Record timing
        total_time = time.time() - start_time
        results['processing_time'] = total_time
        self.inference_times.append(total_time)
        
        return results
    
    def predict_batch(self, images: List[np.ndarray], **kwargs) -> List[Dict]:
        """
        Process multiple images in batch
        
        Args:
            images: List of input images
            **kwargs: Arguments to pass to predict method
            
        Returns:
            List of prediction results
        """
        results = []
        
        for i, image in enumerate(images):
            print(f"Processing image {i+1}/{len(images)}")
            result = self.predict(image, **kwargs)
            results.append(result)
        
        return results
    
    def get_performance_stats(self) -> Dict:
        """
        Get pipeline performance statistics
        
        Returns:
            Dictionary with performance metrics
        """
        if not self.inference_times:
            return {'error': 'No inference data available'}
        
        avg_inference_time = np.mean(self.inference_times)
        min_inference_time = np.min(self.inference_times)
        max_inference_time = np.max(self.inference_times)
        
        success_rate = (self.detection_stats['successful_ocr'] / 
                       max(self.detection_stats['total_detections'], 1))
        
        stats = {
            'total_inferences': len(self.inference_times),
            'avg_inference_time': avg_inference_time,
            'min_inference_time': min_inference_time,
            'max_inference_time': max_inference_time,
            'fps': 1.0 / avg_inference_time if avg_inference_time > 0 else 0,
            'total_detections': self.detection_stats['total_detections'],
            'successful_ocr': self.detection_stats['successful_ocr'],
            'ocr_success_rate': success_rate,
            'models_loaded': self.models_loaded
        }
        
        return stats
    
    def reset_stats(self):
        """Reset performance statistics"""
        self.inference_times = []
        self.detection_stats = {'total_detections': 0, 'successful_ocr': 0}
    
    def save_results(self, results: List[Dict], output_dir: str):
        """
        Save prediction results to files
        
        Args:
            results: List of prediction results
            output_dir: Directory to save results
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Save results as JSON
        import json
        results_file = output_path / 'recognition_results.json'
        
        # Convert numpy arrays to lists for JSON serialization
        serializable_results = []
        for result in results:
            serializable_result = result.copy()
            if 'detections' in serializable_result:
                for detection in serializable_result['detections']:
                    if 'cropped_image' in detection:
                        # Don't save images in JSON, just note their presence
                        detection['has_cropped_image'] = True
                        del detection['cropped_image']
            serializable_results.append(serializable_result)
        
        with open(results_file, 'w') as f:
            json.dump(serializable_results, f, indent=2)
        
        print(f"Results saved to {results_file}")
        
        # Save performance stats
        stats = self.get_performance_stats()
        stats_file = output_path / 'performance_stats.json'
        with open(stats_file, 'w') as f:
            json.dump(stats, f, indent=2)
        
        print(f"Performance stats saved to {stats_file}")
