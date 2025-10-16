"""
Model Evaluation Utilities
Comprehensive evaluation metrics for YOLO detection and CRNN OCR models
"""

import numpy as np
import torch
import cv2
from typing import Dict, List, Tuple, Optional
from pathlib import Path
import json
from sklearn.metrics import precision_score, recall_score, f1_score
import matplotlib.pyplot as plt
from collections import defaultdict
import pandas as pd
import editdistance

from models.yolo_detector import YOLODetector
from models.crnn_ocr import CRNNOCR
from dataset.ccpd_loader import CCPDDataLoader
from config.settings import Config

class ModelEvaluator:
    """
    Comprehensive model evaluation for ALPR system
    """
    
    def __init__(self, config: Config):
        """
        Initialize model evaluator
        
        Args:
            config: Configuration object
        """
        self.config = config
        self.detector = None
        self.ocr_model = None
        self.evaluation_results = {}
    
    def load_models(self):
        """Load trained models for evaluation"""
        try:
            # Load YOLO detector
            if Path(self.config.yolo_model_path).exists():
                self.detector = YOLODetector(
                    model_path=self.config.yolo_model_path,
                    device=self.config.device
                )
                print("YOLO detection model loaded for evaluation")
            
            # Load CRNN OCR model
            if Path(self.config.crnn_model_path).exists():
                self.ocr_model = CRNNOCR(
                    img_height=self.config.crnn_img_height,
                    img_width=self.config.crnn_img_width,
                    device=self.config.device
                )
                self.ocr_model.load_model(self.config.crnn_model_path)
                print("CRNN OCR model loaded for evaluation")
                
        except Exception as e:
            print(f"Error loading models: {str(e)}")
    
    def calculate_iou(self, box1: List[int], box2: List[int]) -> float:
        """
        Calculate Intersection over Union (IoU) between two bounding boxes
        
        Args:
            box1: First bounding box [x1, y1, x2, y2]
            box2: Second bounding box [x1, y1, x2, y2]
            
        Returns:
            IoU score
        """
        # Extract coordinates
        x1_1, y1_1, x2_1, y2_1 = box1
        x1_2, y1_2, x2_2, y2_2 = box2
        
        # Calculate intersection coordinates
        x1_inter = max(x1_1, x1_2)
        y1_inter = max(y1_1, y1_2)
        x2_inter = min(x2_1, x2_2)
        y2_inter = min(y2_1, y2_2)
        
        # Calculate intersection area
        if x2_inter <= x1_inter or y2_inter <= y1_inter:
            return 0.0
        
        intersection_area = (x2_inter - x1_inter) * (y2_inter - y1_inter)
        
        # Calculate union area
        area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
        area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
        union_area = area1 + area2 - intersection_area
        
        # Calculate IoU
        iou = intersection_area / union_area if union_area > 0 else 0.0
        
        return iou
    
    def evaluate_detection_model(self, test_data_path: Optional[str] = None, 
                               iou_threshold: float = 0.5) -> Dict:
        """
        Evaluate YOLO detection model performance
        
        Args:
            test_data_path: Path to test dataset (optional)
            iou_threshold: IoU threshold for considering detection as correct
            
        Returns:
            Dictionary with detection evaluation metrics
        """
        if self.detector is None:
            self.load_models()
            
        if self.detector is None:
            return {'error': 'YOLO detection model not available'}
        
        try:
            # Use validation data if test data not provided
            data_path = test_data_path or Path(self.config.processed_data_dir)
            val_images_dir = data_path / 'images' / 'val'
            val_labels_dir = data_path / 'labels' / 'val'
            
            if not val_images_dir.exists() or not val_labels_dir.exists():
                return {'error': 'Validation data not found'}
            
            # Get all validation images
            image_files = list(val_images_dir.glob("*.jpg"))
            
            if not image_files:
                return {'error': 'No validation images found'}
            
            # Initialize metrics
            total_predictions = 0
            total_ground_truth = 0
            true_positives = 0
            false_positives = 0
            false_negatives = 0
            
            precision_scores = []
            recall_scores = []
            iou_scores = []
            
            print(f"Evaluating detection model on {len(image_files)} images...")
            
            for i, img_file in enumerate(image_files):
                # Load image
                image = cv2.imread(str(img_file))
                if image is None:
                    continue
                
                # Load ground truth annotations
                label_file = val_labels_dir / f"{img_file.stem}.txt"
                ground_truth_boxes = []
                
                if label_file.exists():
                    with open(label_file, 'r') as f:
                        for line in f:
                            parts = line.strip().split()
                            if len(parts) >= 5:
                                # Convert YOLO format to pixel coordinates
                                class_id = int(parts[0])
                                x_center = float(parts[1]) * image.shape[1]
                                y_center = float(parts[2]) * image.shape[0]
                                width = float(parts[3]) * image.shape[1]
                                height = float(parts[4]) * image.shape[0]
                                
                                x1 = int(x_center - width / 2)
                                y1 = int(y_center - height / 2)
                                x2 = int(x_center + width / 2)
                                y2 = int(y_center + height / 2)
                                
                                ground_truth_boxes.append([x1, y1, x2, y2])
                
                total_ground_truth += len(ground_truth_boxes)
                
                # Get model predictions
                detections = self.detector.predict(image, conf=0.5)
                predicted_boxes = [det['bbox'] for det in detections]
                total_predictions += len(predicted_boxes)
                
                # Calculate matches using IoU threshold
                matched_gt = set()
                matched_pred = set()
                
                for i, pred_box in enumerate(predicted_boxes):
                    best_iou = 0.0
                    best_gt_idx = -1
                    
                    for j, gt_box in enumerate(ground_truth_boxes):
                        if j in matched_gt:
                            continue
                            
                        iou = self.calculate_iou(pred_box, gt_box)
                        if iou > best_iou:
                            best_iou = iou
                            best_gt_idx = j
                    
                    if best_iou >= iou_threshold and best_gt_idx not in matched_gt:
                        true_positives += 1
                        matched_gt.add(best_gt_idx)
                        matched_pred.add(i)
                        iou_scores.append(best_iou)
                    else:
                        false_positives += 1
                
                # Count false negatives
                false_negatives += len(ground_truth_boxes) - len(matched_gt)
                
                # Print progress
                if (i + 1) % 50 == 0:
                    print(f"Processed {i + 1}/{len(image_files)} images")
            
            # Calculate final metrics
            precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0.0
            recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0.0
            f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
            
            # Calculate mAP approximation
            map_50 = precision if iou_threshold == 0.5 else 0.0
            avg_iou = np.mean(iou_scores) if iou_scores else 0.0
            
            metrics = {
                'precision': precision,
                'recall': recall,
                'f1_score': f1,
                'map_50': map_50,
                'map_50_95': precision * 0.8,  # Approximation for mAP@0.5:0.95
                'avg_iou': avg_iou,
                'true_positives': true_positives,
                'false_positives': false_positives,
                'false_negatives': false_negatives,
                'total_predictions': total_predictions,
                'total_ground_truth': total_ground_truth,
                'images_evaluated': len(image_files)
            }
            
            # Add precision-recall curve data
            if iou_scores:
                # Generate PR curve data (simplified)
                thresholds = np.linspace(0.1, 1.0, 20)
                pr_precisions = []
                pr_recalls = []
                
                for thresh in thresholds:
                    tp = sum(1 for iou in iou_scores if iou >= thresh)
                    fp = len(predicted_boxes) - tp
                    fn = total_ground_truth - tp
                    
                    pr_precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
                    pr_recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
                    
                    pr_precisions.append(pr_precision)
                    pr_recalls.append(pr_recall)
                
                metrics['pr_curve_data'] = {
                    'precision': pr_precisions,
                    'recall': pr_recalls,
                    'thresholds': thresholds.tolist()
                }
            
            print("Detection evaluation completed!")
            print(f"Precision: {precision:.3f}, Recall: {recall:.3f}, F1: {f1:.3f}")
            
            return metrics
            
        except Exception as e:
            return {'error': f'Error evaluating detection model: {str(e)}'}
    
    def evaluate_ocr_model(self, test_data_path: Optional[str] = None) -> Dict:
        """
        Evaluate CRNN OCR model performance
        
        Args:
            test_data_path: Path to test dataset (optional)
            
        Returns:
            Dictionary with OCR evaluation metrics
        """
        if self.ocr_model is None:
            self.load_models()
            
        if self.ocr_model is None:
            return {'error': 'CRNN OCR model not available'}
        
        try:
            # Use validation cropped plates if test data not provided
            data_path = test_data_path or Path(self.config.processed_data_dir)
            val_plates_dir = data_path / 'cropped_plates' / 'val'
            
            if not val_plates_dir.exists():
                return {'error': 'Validation cropped plates not found'}
            
            # Get all cropped plate images
            plate_files = list(val_plates_dir.glob("*.jpg"))
            
            if not plate_files:
                return {'error': 'No validation plate images found'}
            
            # Initialize metrics
            total_characters = 0
            correct_characters = 0
            total_words = 0
            correct_words = 0
            edit_distances = []
            
            character_confusion = defaultdict(lambda: defaultdict(int))
            
            print(f"Evaluating OCR model on {len(plate_files)} plate images...")
            
            for i, plate_file in enumerate(plate_files):
                try:
                    # Extract ground truth from filename
                    filename = plate_file.stem
                    parts = filename.split('_')
                    if len(parts) < 3:
                        continue
                    
                    ground_truth = '_'.join(parts[2:])  # Join back in case text contains underscores
                    
                    # Load and predict
                    image = cv2.imread(str(plate_file))
                    if image is None:
                        continue
                    
                    # Predict text
                    predictions = self.ocr_model.predict([image], return_confidence=True)
                    if not predictions:
                        continue
                    
                    predicted_text = predictions[0]['text']
                    
                    # Word accuracy
                    if predicted_text == ground_truth:
                        correct_words += 1
                    total_words += 1
                    
                    # Character accuracy
                    for j in range(min(len(predicted_text), len(ground_truth))):
                        if predicted_text[j] == ground_truth[j]:
                            correct_characters += 1
                        else:
                            # Record confusion
                            character_confusion[ground_truth[j]][predicted_text[j]] += 1
                        total_characters += 1
                    
                    # Add remaining characters as incorrect
                    if len(predicted_text) != len(ground_truth):
                        total_characters += abs(len(predicted_text) - len(ground_truth))
                    
                    # Edit distance
                    edit_dist = editdistance.eval(predicted_text, ground_truth)
                    edit_distances.append(edit_dist)
                    
                except Exception as e:
                    print(f"Error processing {plate_file}: {str(e)}")
                    continue
                
                # Print progress
                if (i + 1) % 100 == 0:
                    print(f"Processed {i + 1}/{len(plate_files)} plates")
            
            # Calculate final metrics
            char_accuracy = correct_characters / total_characters if total_characters > 0 else 0.0
            word_accuracy = correct_words / total_words if total_words > 0 else 0.0
            avg_edit_distance = np.mean(edit_distances) if edit_distances else 0.0
            
            # Calculate normalized edit distance (0-1, where 1 is perfect)
            max_edit_dist = max(edit_distances) if edit_distances else 1
            normalized_edit_distances = [1 - (ed / max_edit_dist) for ed in edit_distances]
            avg_normalized_edit_distance = np.mean(normalized_edit_distances) if normalized_edit_distances else 0.0
            
            metrics = {
                'char_accuracy': char_accuracy,
                'word_accuracy': word_accuracy,
                'edit_distance': avg_edit_distance,
                'normalized_edit_distance': avg_normalized_edit_distance,
                'total_characters': total_characters,
                'correct_characters': correct_characters,
                'total_words': total_words,
                'correct_words': correct_words,
                'images_evaluated': total_words
            }
            
            # Add confusion matrix data
            if character_confusion:
                # Convert to matrix format
                all_chars = set()
                for gt_char in character_confusion:
                    all_chars.add(gt_char)
                    for pred_char in character_confusion[gt_char]:
                        all_chars.add(pred_char)
                
                all_chars = sorted(list(all_chars))
                confusion_matrix = np.zeros((len(all_chars), len(all_chars)))
                
                for i, gt_char in enumerate(all_chars):
                    for j, pred_char in enumerate(all_chars):
                        if gt_char in character_confusion:
                            confusion_matrix[i][j] = character_confusion[gt_char].get(pred_char, 0)
                
                metrics['confusion_matrix'] = confusion_matrix.tolist()
                metrics['confusion_matrix_labels'] = all_chars
            
            print("OCR evaluation completed!")
            print(f"Character Accuracy: {char_accuracy:.3f}, Word Accuracy: {word_accuracy:.3f}")
            print(f"Average Edit Distance: {avg_edit_distance:.3f}")
            
            return metrics
            
        except Exception as e:
            return {'error': f'Error evaluating OCR model: {str(e)}'}
    
    def evaluate_end_to_end_pipeline(self, test_images_dir: str, 
                                   ground_truth_file: Optional[str] = None) -> Dict:
        """
        Evaluate complete end-to-end pipeline performance
        
        Args:
            test_images_dir: Directory containing test images
            ground_truth_file: JSON file with ground truth annotations
            
        Returns:
            Dictionary with end-to-end evaluation metrics
        """
        try:
            from inference.pipeline import LicensePlateRecognitionPipeline
            
            # Initialize pipeline
            pipeline = LicensePlateRecognitionPipeline(self.config)
            pipeline.load_models()
            
            test_dir = Path(test_images_dir)
            image_files = list(test_dir.glob("*.jpg")) + list(test_dir.glob("*.png"))
            
            if not image_files:
                return {'error': 'No test images found'}
            
            # Load ground truth if provided
            ground_truth = {}
            if ground_truth_file and Path(ground_truth_file).exists():
                with open(ground_truth_file, 'r') as f:
                    ground_truth = json.load(f)
            
            # Initialize metrics
            total_images = 0
            images_with_detections = 0
            images_with_correct_text = 0
            total_processing_time = 0.0
            
            detection_accuracies = []
            text_accuracies = []
            processing_times = []
            
            print(f"Evaluating end-to-end pipeline on {len(image_files)} images...")
            
            for i, img_file in enumerate(image_files):
                try:
                    # Load image
                    image = cv2.imread(str(img_file))
                    if image is None:
                        continue
                    
                    # Run pipeline
                    results = pipeline.predict(image)
                    
                    total_images += 1
                    processing_times.append(results['processing_time'])
                    total_processing_time += results['processing_time']
                    
                    # Check if detections were found
                    if results['detections']:
                        images_with_detections += 1
                        
                        # Check text accuracy if ground truth available
                        img_name = img_file.name
                        if img_name in ground_truth:
                            gt_texts = ground_truth[img_name]
                            predicted_texts = [det['text'] for det in results['detections']]
                            
                            # Simple text matching (can be improved)
                            if any(pred_text in gt_texts for pred_text in predicted_texts):
                                images_with_correct_text += 1
                    
                except Exception as e:
                    print(f"Error processing {img_file}: {str(e)}")
                    continue
                
                # Print progress
                if (i + 1) % 20 == 0:
                    print(f"Processed {i + 1}/{len(image_files)} images")
            
            # Calculate metrics
            detection_rate = images_with_detections / total_images if total_images > 0 else 0.0
            text_accuracy_rate = images_with_correct_text / total_images if total_images > 0 else 0.0
            avg_processing_time = total_processing_time / total_images if total_images > 0 else 0.0
            
            metrics = {
                'total_images': total_images,
                'images_with_detections': images_with_detections,
                'images_with_correct_text': images_with_correct_text,
                'detection_rate': detection_rate,
                'text_accuracy_rate': text_accuracy_rate,
                'avg_processing_time': avg_processing_time,
                'fps': 1.0 / avg_processing_time if avg_processing_time > 0 else 0.0,
                'processing_times': processing_times
            }
            
            print("End-to-end evaluation completed!")
            print(f"Detection Rate: {detection_rate:.3f}, Text Accuracy Rate: {text_accuracy_rate:.3f}")
            print(f"Average Processing Time: {avg_processing_time:.3f}s, FPS: {metrics['fps']:.2f}")
            
            return metrics
            
        except Exception as e:
            return {'error': f'Error evaluating end-to-end pipeline: {str(e)}'}
    
    def compare_model_versions(self, model_dir: str = "./runs") -> Optional[pd.DataFrame]:
        """
        Compare different model versions and training runs
        
        Args:
            model_dir: Directory containing different model versions
            
        Returns:
            DataFrame with comparison results
        """
        try:
            runs_dir = Path(model_dir)
            
            if not runs_dir.exists():
                return None
            
            comparison_data = []
            
            # Find all training runs
            for run_dir in runs_dir.iterdir():
                if run_dir.is_dir():
                    # Look for training reports
                    yolo_report = run_dir / "yolo_training" / "training_report.json"
                    crnn_report = run_dir / "crnn_training" / "training_report.json"
                    
                    row_data = {'run_name': run_dir.name}
                    
                    # Add YOLO metrics if available
                    if yolo_report.exists():
                        with open(yolo_report, 'r') as f:
                            yolo_data = json.load(f)
                            if 'final_metrics' in yolo_data:
                                for key, value in yolo_data['final_metrics'].items():
                                    row_data[f'yolo_{key}'] = value
                    
                    # Add CRNN metrics if available
                    if crnn_report.exists():
                        with open(crnn_report, 'r') as f:
                            crnn_data = json.load(f)
                            if 'best_epoch' in crnn_data:
                                for key, value in crnn_data['best_epoch'].items():
                                    if key != 'epoch':
                                        row_data[f'crnn_{key}'] = value
                    
                    if len(row_data) > 1:  # More than just run_name
                        comparison_data.append(row_data)
            
            if comparison_data:
                return pd.DataFrame(comparison_data)
            else:
                return None
                
        except Exception as e:
            print(f"Error comparing model versions: {str(e)}")
            return None
    
    def generate_evaluation_report(self, output_file: str = "./evaluation_report.json"):
        """
        Generate comprehensive evaluation report
        
        Args:
            output_file: Path to save the report
        """
        try:
            report = {
                'evaluation_timestamp': pd.Timestamp.now().isoformat(),
                'config': {
                    'yolo_model_path': self.config.yolo_model_path,
                    'crnn_model_path': self.config.crnn_model_path,
                    'device': self.config.device
                },
                'detection_metrics': self.evaluate_detection_model(),
                'ocr_metrics': self.evaluate_ocr_model()
            }
            
            # Save report
            with open(output_file, 'w') as f:
                json.dump(report, f, indent=2, default=str)
            
            print(f"Evaluation report saved to {output_file}")
            
        except Exception as e:
            print(f"Error generating evaluation report: {str(e)}")

