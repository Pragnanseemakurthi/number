"""
Visualization Utilities for License Plate Recognition System
Functions for displaying detection results, training curves, and evaluation metrics
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import Rectangle
import seaborn as sns
from typing import List, Dict, Tuple, Optional
from PIL import Image, ImageDraw, ImageFont
import pandas as pd
from pathlib import Path

class ResultVisualizer:
    """
    Visualization utilities for ALPR system results
    """
    
    def __init__(self):
        """Initialize visualizer with default settings"""
        self.colors = [
            (255, 0, 0),    # Red
            (0, 255, 0),    # Green
            (0, 0, 255),    # Blue
            (255, 255, 0),  # Yellow
            (255, 0, 255),  # Magenta
            (0, 255, 255),  # Cyan
            (128, 0, 128),  # Purple
            (255, 165, 0),  # Orange
        ]
        
        # Try to load a font for text rendering
        self.font_size = 20
        try:
            # Use default system font
            self.font = ImageFont.truetype("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf", self.font_size)
        except:
            try:
                # Fallback to default PIL font
                self.font = ImageFont.load_default()
            except:
                self.font = None
    
    def draw_bounding_box(self, image: np.ndarray, bbox: List[int], 
                         text: str = "", confidence: float = 0.0,
                         color: Tuple[int, int, int] = (0, 255, 0),
                         thickness: int = 2) -> np.ndarray:
        """
        Draw bounding box on image
        
        Args:
            image: Input image
            bbox: Bounding box coordinates [x1, y1, x2, y2]
            text: Text to display above the box
            confidence: Confidence score
            color: Box color (BGR format)
            thickness: Line thickness
            
        Returns:
            Image with bounding box drawn
        """
        x1, y1, x2, y2 = bbox
        
        # Draw bounding box
        cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)
        
        # Prepare text
        if text or confidence > 0:
            label = f"{text}"
            if confidence > 0:
                label += f" ({confidence:.2f})"
            
            # Calculate text size
            font_scale = 0.6
            font_thickness = 1
            (text_width, text_height), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness
            )
            
            # Draw text background
            cv2.rectangle(
                image,
                (x1, y1 - text_height - baseline - 5),
                (x1 + text_width + 5, y1),
                color,
                -1
            )
            
            # Draw text
            cv2.putText(
                image,
                label,
                (x1 + 2, y1 - baseline - 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (255, 255, 255),
                font_thickness
            )
        
        return image
    
    def draw_results(self, image: np.ndarray, results: Dict, 
                    show_confidence: bool = True,
                    show_cropped_plates: bool = False) -> np.ndarray:
        """
        Draw complete detection and recognition results on image
        
        Args:
            image: Input image
            results: Results dictionary from pipeline
            show_confidence: Whether to show confidence scores
            show_cropped_plates: Whether to show cropped plate images
            
        Returns:
            Annotated image
        """
        # Make a copy of the image
        annotated_image = image.copy()
        
        if 'detections' not in results or not results['detections']:
            return annotated_image
        
        detections = results['detections']
        
        for i, detection in enumerate(detections):
            # Get color for this detection
            color = self.colors[i % len(self.colors)]
            
            # Extract information
            bbox = detection['bbox']
            text = detection.get('text', '')
            detection_conf = detection.get('detection_conf', 0.0)
            ocr_conf = detection.get('ocr_conf', 0.0)
            
            # Prepare display text
            display_text = text
            if show_confidence:
                display_text += f"\nDet: {detection_conf:.2f}"
                display_text += f"\nOCR: {ocr_conf:.2f}"
            
            # Draw bounding box and text
            annotated_image = self.draw_bounding_box(
                annotated_image, bbox, display_text, 0.0, color, 2
            )
            
            # Add detection number
            cv2.putText(
                annotated_image,
                f"#{i+1}",
                (bbox[0], bbox[1] - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                color,
                2
            )
        
        return annotated_image
    
    def create_detection_summary_image(self, image: np.ndarray, results: Dict) -> np.ndarray:
        """
        Create a summary image with original image and cropped plates
        
        Args:
            image: Original image
            results: Detection results
            
        Returns:
            Summary image with original and cropped plates
        """
        if 'detections' not in results or not results['detections']:
            return image
        
        detections = results['detections']
        
        # Calculate layout
        num_plates = len(detections)
        plates_per_row = min(4, num_plates)
        num_rows = (num_plates + plates_per_row - 1) // plates_per_row
        
        # Resize original image
        display_height = 400
        aspect_ratio = image.shape[1] / image.shape[0]
        display_width = int(display_height * aspect_ratio)
        resized_image = cv2.resize(image, (display_width, display_height))
        
        # Draw detections on resized image
        annotated_image = self.draw_results(resized_image, {
            'detections': [
                {
                    **det,
                    'bbox': [
                        int(det['bbox'][0] * display_width / image.shape[1]),
                        int(det['bbox'][1] * display_height / image.shape[0]),
                        int(det['bbox'][2] * display_width / image.shape[1]),
                        int(det['bbox'][3] * display_height / image.shape[0])
                    ]
                }
                for det in detections
            ]
        })
        
        # Prepare cropped plates
        plate_height = 80
        plate_width = 200
        
        # Create summary canvas
        summary_width = max(display_width, plates_per_row * (plate_width + 10))
        summary_height = display_height + 20 + num_rows * (plate_height + 30)
        summary_image = np.zeros((summary_height, summary_width, 3), dtype=np.uint8)
        
        # Place original image
        x_offset = (summary_width - display_width) // 2
        summary_image[0:display_height, x_offset:x_offset+display_width] = annotated_image
        
        # Place cropped plates
        y_start = display_height + 20
        for i, detection in enumerate(detections):
            if 'cropped_image' not in detection:
                continue
            
            row = i // plates_per_row
            col = i % plates_per_row
            
            x = col * (plate_width + 10) + (summary_width - plates_per_row * (plate_width + 10)) // 2
            y = y_start + row * (plate_height + 30)
            
            # Resize cropped plate
            cropped_plate = detection['cropped_image']
            resized_plate = cv2.resize(cropped_plate, (plate_width, plate_height))
            
            # Place plate
            summary_image[y:y+plate_height, x:x+plate_width] = resized_plate
            
            # Add text label
            text = f"#{i+1}: {detection.get('text', 'N/A')}"
            cv2.putText(
                summary_image,
                text,
                (x, y + plate_height + 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1
            )
        
        return summary_image
    
    def plot_training_metrics(self, history: List[Dict], 
                            save_path: Optional[str] = None) -> str:
        """
        Plot training metrics from history
        
        Args:
            history: List of epoch metrics dictionaries
            save_path: Path to save the plot
            
        Returns:
            Path to saved plot
        """
        if not history:
            raise ValueError("No training history provided")
        
        # Convert to DataFrame
        df = pd.DataFrame(history)
        
        # Determine available metrics
        metric_columns = [col for col in df.columns if col != 'epoch']
        
        # Create subplots
        n_metrics = len(metric_columns)
        n_cols = min(3, n_metrics)
        n_rows = (n_metrics + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5 * n_rows))
        if n_rows == 1 and n_cols == 1:
            axes = [axes]
        elif n_rows == 1:
            axes = axes.reshape(1, -1)
        elif n_cols == 1:
            axes = axes.reshape(-1, 1)
        
        # Plot each metric
        for i, metric in enumerate(metric_columns):
            row = i // n_cols
            col = i % n_cols
            
            if n_rows > 1:
                ax = axes[row, col]
            else:
                ax = axes[col]
            
            ax.plot(df['epoch'], df[metric], linewidth=2, marker='o', markersize=3)
            ax.set_title(f'{metric.replace("_", " ").title()}')
            ax.set_xlabel('Epoch')
            ax.set_ylabel(metric.replace("_", " ").title())
            ax.grid(True, alpha=0.3)
        
        # Hide unused subplots
        for i in range(n_metrics, n_rows * n_cols):
            row = i // n_cols
            col = i % n_cols
            if n_rows > 1:
                axes[row, col].set_visible(False)
            else:
                axes[col].set_visible(False)
        
        plt.tight_layout()
        
        # Save plot
        if save_path is None:
            save_path = "training_metrics.png"
        
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        return save_path
    
    def plot_confusion_matrix(self, confusion_matrix: np.ndarray, 
                            labels: List[str],
                            save_path: Optional[str] = None,
                            normalize: bool = True) -> str:
        """
        Plot confusion matrix
        
        Args:
            confusion_matrix: Confusion matrix array
            labels: Class labels
            save_path: Path to save the plot
            normalize: Whether to normalize the matrix
            
        Returns:
            Path to saved plot
        """
        # Normalize if requested
        if normalize:
            cm = confusion_matrix.astype('float') / confusion_matrix.sum(axis=1)[:, np.newaxis]
            title = 'Normalized Confusion Matrix'
            fmt = '.2f'
        else:
            cm = confusion_matrix
            title = 'Confusion Matrix'
            fmt = 'd'
        
        # Create plot
        plt.figure(figsize=(max(8, len(labels) * 0.8), max(6, len(labels) * 0.6)))
        
        sns.heatmap(cm, annot=True, fmt=fmt, cmap='Blues',
                   xticklabels=labels, yticklabels=labels)
        
        plt.title(title)
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.tight_layout()
        
        # Save plot
        if save_path is None:
            save_path = "confusion_matrix.png"
        
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        return save_path
    
    def plot_precision_recall_curve(self, precision: List[float], 
                                   recall: List[float],
                                   save_path: Optional[str] = None) -> str:
        """
        Plot precision-recall curve
        
        Args:
            precision: List of precision values
            recall: List of recall values
            save_path: Path to save the plot
            
        Returns:
            Path to saved plot
        """
        plt.figure(figsize=(8, 6))
        
        plt.plot(recall, precision, linewidth=2, marker='o', markersize=4)
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title('Precision-Recall Curve')
        plt.grid(True, alpha=0.3)
        plt.xlim([0, 1])
        plt.ylim([0, 1])
        
        # Calculate AUC
        auc = np.trapz(precision, recall)
        plt.text(0.6, 0.2, f'AUC = {auc:.3f}', fontsize=12,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.7))
        
        plt.tight_layout()
        
        # Save plot
        if save_path is None:
            save_path = "precision_recall_curve.png"
        
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        return save_path
    
    def create_evaluation_dashboard(self, detection_metrics: Dict, 
                                  ocr_metrics: Dict,
                                  save_path: Optional[str] = None) -> str:
        """
        Create comprehensive evaluation dashboard
        
        Args:
            detection_metrics: Detection evaluation metrics
            ocr_metrics: OCR evaluation metrics
            save_path: Path to save the dashboard
            
        Returns:
            Path to saved dashboard
        """
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
        # Detection Metrics Bar Plot
        det_metrics = ['precision', 'recall', 'f1_score', 'map_50']
        det_values = [detection_metrics.get(m, 0) for m in det_metrics]
        
        axes[0, 0].bar(det_metrics, det_values, color=['skyblue', 'lightgreen', 'coral', 'gold'])
        axes[0, 0].set_title('Detection Model Metrics')
        axes[0, 0].set_ylabel('Score')
        axes[0, 0].set_ylim([0, 1])
        for i, v in enumerate(det_values):
            axes[0, 0].text(i, v + 0.02, f'{v:.3f}', ha='center', fontweight='bold')
        
        # OCR Metrics Bar Plot
        ocr_metric_names = ['char_accuracy', 'word_accuracy']
        ocr_values = [ocr_metrics.get(m, 0) for m in ocr_metric_names]
        
        axes[0, 1].bar(ocr_metric_names, ocr_values, color=['lightcoral', 'lightblue'])
        axes[0, 1].set_title('OCR Model Metrics')
        axes[0, 1].set_ylabel('Accuracy')
        axes[0, 1].set_ylim([0, 1])
        for i, v in enumerate(ocr_values):
            axes[0, 1].text(i, v + 0.02, f'{v:.3f}', ha='center', fontweight='bold')
        
        # Precision-Recall Curve
        if 'pr_curve_data' in detection_metrics:
            pr_data = detection_metrics['pr_curve_data']
            axes[0, 2].plot(pr_data['recall'], pr_data['precision'], 'b-', linewidth=2)
            axes[0, 2].set_xlabel('Recall')
            axes[0, 2].set_ylabel('Precision')
            axes[0, 2].set_title('Precision-Recall Curve')
            axes[0, 2].grid(True, alpha=0.3)
        else:
            axes[0, 2].text(0.5, 0.5, 'No PR Curve Data', ha='center', va='center')
            axes[0, 2].set_title('Precision-Recall Curve')
        
        # Detection Statistics Pie Chart
        det_stats = [
            detection_metrics.get('true_positives', 0),
            detection_metrics.get('false_positives', 0),
            detection_metrics.get('false_negatives', 0)
        ]
        det_labels = ['True Positives', 'False Positives', 'False Negatives']
        
        if sum(det_stats) > 0:
            axes[1, 0].pie(det_stats, labels=det_labels, autopct='%1.1f%%',
                          colors=['lightgreen', 'lightcoral', 'lightyellow'])
        axes[1, 0].set_title('Detection Results Distribution')
        
        # OCR Statistics
        ocr_stats = [
            ocr_metrics.get('correct_characters', 0),
            ocr_metrics.get('total_characters', 0) - ocr_metrics.get('correct_characters', 0)
        ]
        ocr_labels = ['Correct Characters', 'Incorrect Characters']
        
        if sum(ocr_stats) > 0:
            axes[1, 1].pie(ocr_stats, labels=ocr_labels, autopct='%1.1f%%',
                          colors=['lightblue', 'lightpink'])
        axes[1, 1].set_title('Character Recognition Distribution')
        
        # Summary Text
        summary_text = f"""
        EVALUATION SUMMARY
        
        Detection Model:
        • Precision: {detection_metrics.get('precision', 0):.3f}
        • Recall: {detection_metrics.get('recall', 0):.3f}
        • F1-Score: {detection_metrics.get('f1_score', 0):.3f}
        • mAP@0.5: {detection_metrics.get('map_50', 0):.3f}
        
        OCR Model:
        • Character Accuracy: {ocr_metrics.get('char_accuracy', 0):.3f}
        • Word Accuracy: {ocr_metrics.get('word_accuracy', 0):.3f}
        • Avg Edit Distance: {ocr_metrics.get('edit_distance', 0):.3f}
        
        Dataset Size:
        • Detection Images: {detection_metrics.get('images_evaluated', 0)}
        • OCR Images: {ocr_metrics.get('images_evaluated', 0)}
        """
        
        axes[1, 2].text(0.05, 0.95, summary_text, transform=axes[1, 2].transAxes,
                       fontsize=10, verticalalignment='top', fontfamily='monospace')
        axes[1, 2].set_xlim([0, 1])
        axes[1, 2].set_ylim([0, 1])
        axes[1, 2].axis('off')
        
        plt.tight_layout()
        
        # Save dashboard
        if save_path is None:
            save_path = "evaluation_dashboard.png"
        
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        return save_path
    
    def visualize_dataset_statistics(self, dataset_info: Dict,
                                   save_path: Optional[str] = None) -> str:
        """
        Visualize dataset statistics
        
        Args:
            dataset_info: Dataset information dictionary
            save_path: Path to save the visualization
            
        Returns:
            Path to saved plot
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Dataset Split
        split_data = [
            dataset_info.get('train_images', 0),
            dataset_info.get('val_images', 0)
        ]
        split_labels = ['Training', 'Validation']
        
        axes[0, 0].pie(split_data, labels=split_labels, autopct='%1.1f%%',
                      colors=['lightblue', 'lightgreen'])
        axes[0, 0].set_title(f"Dataset Split (Total: {dataset_info.get('total_images', 0)} images)")
        
        # Weather Distribution
        weather_dist = dataset_info.get('weather_distribution', {})
        if weather_dist:
            weather_names = list(weather_dist.keys())[:8]  # Top 8 weather conditions
            weather_counts = [weather_dist[name] for name in weather_names]
            
            axes[0, 1].bar(weather_names, weather_counts, color='skyblue')
            axes[0, 1].set_title('Weather Condition Distribution')
            axes[0, 1].set_ylabel('Number of Images')
            axes[0, 1].tick_params(axis='x', rotation=45)
        
        # Character Distribution (Top 20)
        char_dist = dataset_info.get('character_distribution', {})
        if char_dist:
            # Sort by frequency and take top 20
            sorted_chars = sorted(char_dist.items(), key=lambda x: x[1], reverse=True)[:20]
            char_names = [item[0] for item in sorted_chars]
            char_counts = [item[1] for item in sorted_chars]
            
            axes[1, 0].bar(char_names, char_counts, color='lightcoral')
            axes[1, 0].set_title('Top 20 Character Frequency')
            axes[1, 0].set_ylabel('Frequency')
            axes[1, 0].tick_params(axis='x', rotation=45)
        
        # Dataset Statistics Text
        stats_text = f"""
        DATASET STATISTICS
        
        • Total Images: {dataset_info.get('total_images', 0):,}
        • Training Images: {dataset_info.get('train_images', 0):,}
        • Validation Images: {dataset_info.get('val_images', 0):,}
        • Unique Characters: {dataset_info.get('unique_characters', 0)}
        • Avg Plate Length: {dataset_info.get('avg_plate_length', 0):.1f}
        • Weather Conditions: {len(weather_dist)}
        """
        
        axes[1, 1].text(0.05, 0.95, stats_text, transform=axes[1, 1].transAxes,
                       fontsize=12, verticalalignment='top', fontfamily='monospace')
        axes[1, 1].set_xlim([0, 1])
        axes[1, 1].set_ylim([0, 1])
        axes[1, 1].axis('off')
        
        plt.tight_layout()
        
        # Save plot
        if save_path is None:
            save_path = "dataset_statistics.png"
        
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        return save_path

