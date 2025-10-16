"""
YOLOv8 Training Pipeline for License Plate Detection
"""

import os
import torch
import yaml
from pathlib import Path
from typing import Dict, Optional, Callable
import matplotlib.pyplot as plt
import pandas as pd
from datetime import datetime

try:
    from ultralytics import YOLO
    ULTRALYTICS_AVAILABLE = True
except ImportError:
    ULTRALYTICS_AVAILABLE = False

from models.yolo_detector import YOLODetector
from config.settings import Config

class YOLOTrainer:
    """
    YOLOv8 training pipeline for license plate detection
    """
    
    def __init__(self, config: Config):
        """
        Initialize YOLOv8 trainer
        
        Args:
            config: Configuration object
        """
        self.config = config
        self.detector = YOLODetector()
        self.training_results = None
        
        # Create output directories
        self.output_dir = Path(config.output_dir) / "yolo_training"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Training history
        self.training_history = []
    
    def prepare_dataset(self) -> str:
        """
        Prepare dataset configuration for YOLO training
        
        Returns:
            Path to dataset YAML file
        """
        data_dir = Path(self.config.processed_data_dir)
        
        if not data_dir.exists():
            raise ValueError(f"Processed data directory not found: {data_dir}")
        
        # Create dataset YAML configuration
        dataset_config = {
            'path': str(data_dir.absolute()),
            'train': 'images/train',
            'val': 'images/val',
            'nc': 1,  # Number of classes
            'names': ['license_plate']
        }
        
        yaml_path = self.output_dir / "dataset.yaml"
        with open(yaml_path, 'w') as f:
            yaml.dump(dataset_config, f, default_flow_style=False)
        
        print(f"Created dataset configuration: {yaml_path}")
        return str(yaml_path)
    
    def setup_model(self, pretrained: str = 'yolov8n.pt'):
        """
        Setup YOLOv8 model for training
        
        Args:
            pretrained: Pretrained model name or path
            
        Returns:
            YOLO model instance or None if ultralytics not available
        """
        if not ULTRALYTICS_AVAILABLE:
            print("Cannot setup YOLO model - ultralytics not available")
            return None
            
        try:
            model = YOLO(pretrained)
            print(f"Loaded pretrained YOLOv8 model: {pretrained}")
            return model
        except Exception as e:
            print(f"Error loading pretrained model: {str(e)}")
            # Fallback to nano model
            return YOLO('yolov8n.pt')
    
    def train(self, progress_callback: Optional[Callable] = None) -> Dict:
        """
        Train YOLOv8 model
        
        Args:
            progress_callback: Optional callback for training progress
            
        Returns:
            Training results dictionary
        """
        if not ULTRALYTICS_AVAILABLE:
            return {
                'success': False,
                'error': 'ultralytics not available on this platform'
            }
            
        try:
            # Prepare dataset
            dataset_yaml = self.prepare_dataset()
            
            # Setup model
            model = self.setup_model()
            
            if model is None:
                return {
                    'success': False,
                    'error': 'Failed to setup YOLO model'
                }
            
            # Training parameters
            train_args = {
                'data': dataset_yaml,
                'epochs': self.config.yolo_epochs,
                'imgsz': self.config.yolo_img_size,
                'batch': self.config.yolo_batch_size,
                'lr0': self.config.yolo_learning_rate,
                'patience': self.config.yolo_patience,
                'save': True,
                'plots': True,
                'device': self.config.device,
                'project': str(self.output_dir),
                'name': 'license_plate_detection',
                'exist_ok': True,
                'pretrained': True,
                'optimizer': 'AdamW',
                'verbose': True,
                'seed': 42,
                'workers': self.config.yolo_workers,
                'close_mosaic': 10,  # Disable mosaic augmentation for last 10 epochs
                'mixup': 0.1,  # Mixup augmentation probability
                'copy_paste': 0.1,  # Copy paste augmentation probability
            }
            
            print("Starting YOLOv8 training...")
            print(f"Training parameters: {train_args}")
            
            # Start training
            results = model.train(**train_args)
            
            # Store results
            self.training_results = results
            
            # Save best model path
            best_model_path = results.save_dir / 'weights' / 'best.pt'
            self.config.yolo_model_path = str(best_model_path)
            
            # Generate training report
            training_report = self.generate_training_report(results)
            
            # Call progress callback if provided
            if progress_callback:
                progress_callback(
                    self.config.yolo_epochs, 
                    self.config.yolo_epochs, 
                    training_report['final_metrics']
                )
            
            print("YOLOv8 training completed successfully!")
            print(f"Best model saved at: {best_model_path}")
            
            return {
                'success': True,
                'results': results,
                'best_model_path': str(best_model_path),
                'save_dir': str(results.save_dir),
                'training_report': training_report
            }
            
        except Exception as e:
            error_msg = f"Error during YOLOv8 training: {str(e)}"
            print(error_msg)
            return {
                'success': False,
                'error': error_msg
            }
    
    def generate_training_report(self, results) -> Dict:
        """
        Generate comprehensive training report
        
        Args:
            results: Training results from YOLO
            
        Returns:
            Training report dictionary
        """
        try:
            # Extract metrics from results
            save_dir = Path(results.save_dir)
            results_csv = save_dir / 'results.csv'
            
            report = {
                'training_completed': datetime.now().isoformat(),
                'save_directory': str(save_dir),
                'epochs_completed': self.config.yolo_epochs,
                'final_metrics': {}
            }
            
            # Read training results if CSV exists
            if results_csv.exists():
                df = pd.read_csv(results_csv)
                
                # Get final epoch metrics
                final_row = df.iloc[-1]
                report['final_metrics'] = {
                    'train_loss': float(final_row.get('train/box_loss', 0)),
                    'val_loss': float(final_row.get('val/box_loss', 0)),
                    'precision': float(final_row.get('metrics/precision(B)', 0)),
                    'recall': float(final_row.get('metrics/recall(B)', 0)),
                    'mAP50': float(final_row.get('metrics/mAP50(B)', 0)),
                    'mAP50_95': float(final_row.get('metrics/mAP50-95(B)', 0))
                }
                
                # Training history for plotting
                report['training_history'] = df.to_dict('records')
            
            # Model information
            report['model_info'] = {
                'model_type': 'YOLOv8',
                'input_size': self.config.yolo_img_size,
                'batch_size': self.config.yolo_batch_size,
                'learning_rate': self.config.yolo_learning_rate,
                'device': self.config.device
            }
            
            # Save report
            report_path = save_dir / 'training_report.json'
            import json
            with open(report_path, 'w') as f:
                json.dump(report, f, indent=2)
            
            return report
            
        except Exception as e:
            print(f"Error generating training report: {str(e)}")
            return {'error': str(e)}
    
    def plot_training_curves(self, save_path: Optional[str] = None) -> str:
        """
        Plot training curves
        
        Args:
            save_path: Path to save the plot
            
        Returns:
            Path to saved plot
        """
        if self.training_results is None:
            raise ValueError("No training results available")
        
        try:
            save_dir = Path(self.training_results.save_dir)
            results_csv = save_dir / 'results.csv'
            
            if not results_csv.exists():
                raise FileNotFoundError("Training results CSV not found")
            
            # Read results
            df = pd.read_csv(results_csv)
            
            # Create plots
            fig, axes = plt.subplots(2, 2, figsize=(15, 10))
            
            # Loss curves
            axes[0, 0].plot(df['epoch'], df['train/box_loss'], label='Train Loss', color='blue')
            axes[0, 0].plot(df['epoch'], df['val/box_loss'], label='Val Loss', color='red')
            axes[0, 0].set_title('Box Loss')
            axes[0, 0].set_xlabel('Epoch')
            axes[0, 0].set_ylabel('Loss')
            axes[0, 0].legend()
            axes[0, 0].grid(True)
            
            # Precision and Recall
            axes[0, 1].plot(df['epoch'], df['metrics/precision(B)'], label='Precision', color='green')
            axes[0, 1].plot(df['epoch'], df['metrics/recall(B)'], label='Recall', color='orange')
            axes[0, 1].set_title('Precision and Recall')
            axes[0, 1].set_xlabel('Epoch')
            axes[0, 1].set_ylabel('Score')
            axes[0, 1].legend()
            axes[0, 1].grid(True)
            
            # mAP curves
            axes[1, 0].plot(df['epoch'], df['metrics/mAP50(B)'], label='mAP@0.5', color='purple')
            axes[1, 0].plot(df['epoch'], df['metrics/mAP50-95(B)'], label='mAP@0.5:0.95', color='brown')
            axes[1, 0].set_title('Mean Average Precision')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('mAP')
            axes[1, 0].legend()
            axes[1, 0].grid(True)
            
            # Learning rate
            if 'lr/pg0' in df.columns:
                axes[1, 1].plot(df['epoch'], df['lr/pg0'], label='Learning Rate', color='cyan')
                axes[1, 1].set_title('Learning Rate Schedule')
                axes[1, 1].set_xlabel('Epoch')
                axes[1, 1].set_ylabel('Learning Rate')
                axes[1, 1].legend()
                axes[1, 1].grid(True)
            
            plt.tight_layout()
            
            # Save plot
            if save_path is None:
                save_path = save_dir / 'training_curves.png'
            
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            print(f"Training curves saved to: {save_path}")
            return str(save_path)
            
        except Exception as e:
            print(f"Error plotting training curves: {str(e)}")
            return ""
    
    def validate_model(self, model_path: Optional[str] = None) -> Dict:
        """
        Validate trained model
        
        Args:
            model_path: Path to model weights (optional)
            
        Returns:
            Validation results dictionary
        """
        if not ULTRALYTICS_AVAILABLE:
            return {
                'success': False,
                'error': 'ultralytics not available on this platform'
            }
            
        try:
            if model_path is None:
                if self.training_results is None:
                    raise ValueError("No trained model available")
                model_path = self.training_results.save_dir / 'weights' / 'best.pt'
            
            # Load model
            model = YOLO(model_path)
            
            # Prepare dataset
            dataset_yaml = self.prepare_dataset()
            
            # Run validation
            val_results = model.val(
                data=dataset_yaml,
                imgsz=self.config.yolo_img_size,
                device=self.config.device,
                plots=True
            )
            
            # Extract validation metrics
            metrics = {
                'mAP50': float(val_results.box.map50),
                'mAP50_95': float(val_results.box.map),
                'precision': float(val_results.box.mp),
                'recall': float(val_results.box.mr),
                'f1_score': 2 * (val_results.box.mp * val_results.box.mr) / (val_results.box.mp + val_results.box.mr + 1e-8)
            }
            
            print("Validation completed!")
            print(f"Validation metrics: {metrics}")
            
            return {
                'success': True,
                'metrics': metrics,
                'results': val_results
            }
            
        except Exception as e:
            error_msg = f"Error during validation: {str(e)}"
            print(error_msg)
            return {
                'success': False,
                'error': error_msg
            }
    
    def export_model(self, format: str = 'onnx', model_path: Optional[str] = None) -> Dict:
        """
        Export trained model to different formats
        
        Args:
            format: Export format ('onnx', 'torchscript', etc.)
            model_path: Path to model weights (optional)
            
        Returns:
            Export results dictionary
        """
        if not ULTRALYTICS_AVAILABLE:
            return {
                'success': False,
                'error': 'ultralytics not available on this platform'
            }
            
        try:
            if model_path is None:
                if self.training_results is None:
                    raise ValueError("No trained model available")
                model_path = self.training_results.save_dir / 'weights' / 'best.pt'
            
            # Load and export model
            model = YOLO(model_path)
            exported_path = model.export(format=format)
            
            print(f"Model exported to {format} format: {exported_path}")
            
            return {
                'success': True,
                'exported_path': str(exported_path),
                'format': format
            }
            
        except Exception as e:
            error_msg = f"Error exporting model: {str(e)}"
            print(error_msg)
            return {
                'success': False,
                'error': error_msg
            }
