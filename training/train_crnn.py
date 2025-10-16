"""
CRNN Training Pipeline for License Plate OCR
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import cv2
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Callable
from PIL import Image
import matplotlib.pyplot as plt
import pandas as pd
from datetime import datetime
import json
import random

from models.crnn_ocr import CRNNOCR, CRNN
from config.settings import Config

class LicensePlateDataset(Dataset):
    """
    Dataset for license plate OCR training
    """
    
    def __init__(self, data_dir: str, split: str = 'train', transform=None):
        """
        Initialize dataset
        
        Args:
            data_dir: Path to processed data directory
            split: Data split ('train' or 'val')
            transform: Image transformations
        """
        self.data_dir = Path(data_dir)
        self.split = split
        self.transform = transform
        
        # Load cropped license plate images
        self.cropped_dir = self.data_dir / 'cropped_plates' / split
        
        if not self.cropped_dir.exists():
            raise ValueError(f"Cropped plates directory not found: {self.cropped_dir}")
        
        # Get all image files with text annotations
        self.samples = []
        self._load_samples()
        
        print(f"Loaded {len(self.samples)} samples for {split} split")
    
    def _load_samples(self):
        """Load all samples with text annotations"""
        image_files = list(self.cropped_dir.glob("*.jpg"))
        
        for img_path in image_files:
            # Extract text from filename (format: split_index_platetext.jpg)
            filename = img_path.stem
            parts = filename.split('_')
            
            if len(parts) >= 3:
                plate_text = '_'.join(parts[2:])  # Join back in case text contains underscores
                
                # Validate that image exists and is readable
                if img_path.exists():
                    self.samples.append({
                        'image_path': str(img_path),
                        'text': plate_text
                    })
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Dict:
        sample = self.samples[idx]
        
        # Load image
        image = cv2.imread(sample['image_path'])
        if image is None:
            # Return a blank image if loading fails
            image = np.zeros((64, 256, 3), dtype=np.uint8)
        
        # Convert BGR to RGB
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Apply transforms if provided
        if self.transform:
            image = self.transform(Image.fromarray(image))
        else:
            # Manual preprocessing if no transform available
            # Normalize to [0, 1]
            image = image.astype(np.float32) / 255.0
            
            # Apply normalization
            mean = np.array([0.485, 0.456, 0.406])
            std = np.array([0.229, 0.224, 0.225])
            image = (image - mean) / std
            
            # Convert to tensor [C, H, W]
            image = torch.from_numpy(image.transpose(2, 0, 1)).float()
        
        return {
            'image': image,
            'text': sample['text'],
            'image_path': sample['image_path']
        }

class CRNNTrainer:
    """
    CRNN training pipeline for license plate OCR
    """
    
    def __init__(self, config: Config):
        """
        Initialize CRNN trainer
        
        Args:
            config: Configuration object
        """
        self.config = config
        self.device = config.device
        
        # Initialize CRNN OCR
        self.crnn_ocr = CRNNOCR(
            img_height=config.crnn_img_height,
            img_width=config.crnn_img_width,
            device=self.device
        )
        
        # Build model
        self.model = self.crnn_ocr.build_model(
            hidden_size=config.crnn_hidden_size,
            num_layers=2
        )
        
        # Create output directories
        self.output_dir = Path(config.output_dir) / "crnn_training"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Training components
        self.optimizer = None
        self.criterion = None
        self.train_loader = None
        self.val_loader = None
        
        # Training history
        self.training_history = []
    
    def prepare_data(self) -> Tuple[DataLoader, DataLoader]:
        """
        Prepare training and validation data loaders
        
        Returns:
            Tuple of (train_loader, val_loader)
        """
        data_dir = Path(self.config.processed_data_dir)
        
        if not data_dir.exists():
            raise ValueError(f"Processed data directory not found: {data_dir}")
        
        # Create datasets
        train_dataset = LicensePlateDataset(
            data_dir=str(data_dir),
            split='train',
            transform=self.crnn_ocr.transform
        )
        
        val_dataset = LicensePlateDataset(
            data_dir=str(data_dir),
            split='val',
            transform=self.crnn_ocr.transform
        )
        
        # Create data loaders
        self.train_loader = DataLoader(
            train_dataset,
            batch_size=self.config.crnn_batch_size,
            shuffle=True,
            num_workers=2,
            pin_memory=True,
            collate_fn=self._collate_fn
        )
        
        self.val_loader = DataLoader(
            val_dataset,
            batch_size=self.config.crnn_batch_size,
            shuffle=False,
            num_workers=2,
            pin_memory=True,
            collate_fn=self._collate_fn
        )
        
        print(f"Training batches: {len(self.train_loader)}")
        print(f"Validation batches: {len(self.val_loader)}")
        
        return self.train_loader, self.val_loader
    
    def _collate_fn(self, batch):
        """
        Custom collate function for batching
        """
        images = []
        texts = []
        
        for item in batch:
            images.append(item['image'])
            texts.append(item['text'])
        
        # Stack images
        images = torch.stack(images, dim=0)
        
        # Encode texts
        encoded_texts = []
        text_lengths = []
        
        for text in texts:
            encoded = self.crnn_ocr.encode_text(text)
            encoded_texts.extend(encoded)
            text_lengths.append(len(encoded))
        
        # Convert to tensors
        encoded_texts = torch.tensor(encoded_texts, dtype=torch.long)
        text_lengths = torch.tensor(text_lengths, dtype=torch.long)
        
        return {
            'images': images,
            'texts': texts,
            'encoded_texts': encoded_texts,
            'text_lengths': text_lengths
        }
    
    def setup_training(self):
        """Setup optimizer and loss function"""
        # Optimizer
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=self.config.crnn_learning_rate,
            weight_decay=1e-4
        )
        
        # CTC Loss
        self.criterion = nn.CTCLoss(blank=self.crnn_ocr.num_chars - 1, zero_infinity=True)
        
        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=0.5,
            patience=10,
            verbose=True
        )
    
    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """
        Train for one epoch
        
        Args:
            epoch: Current epoch number
            
        Returns:
            Dictionary with training metrics
        """
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        for batch_idx, batch in enumerate(self.train_loader):
            images = batch['images'].to(self.device)
            encoded_texts = batch['encoded_texts'].to(self.device)
            text_lengths = batch['text_lengths']
            
            # Forward pass
            predictions = self.model(images)  # [seq_len, batch_size, num_chars]
            
            # Calculate input lengths (sequence length after CNN)
            batch_size = images.size(0)
            input_lengths = torch.full(
                size=(batch_size,),
                fill_value=predictions.size(0),
                dtype=torch.long
            )
            
            # CTC Loss
            loss = self.criterion(predictions, encoded_texts, input_lengths, text_lengths)
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
            
            # Print progress
            if batch_idx % 50 == 0:
                print(f'Epoch {epoch}, Batch {batch_idx}/{len(self.train_loader)}, Loss: {loss.item():.4f}')
        
        avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
        
        return {
            'train_loss': avg_loss,
            'learning_rate': self.optimizer.param_groups[0]['lr']
        }
    
    def validate_epoch(self, epoch: int) -> Dict[str, float]:
        """
        Validate for one epoch
        
        Args:
            epoch: Current epoch number
            
        Returns:
            Dictionary with validation metrics
        """
        self.model.eval()
        total_loss = 0.0
        correct_predictions = 0
        total_predictions = 0
        character_correct = 0
        character_total = 0
        
        with torch.no_grad():
            for batch_idx, batch in enumerate(self.val_loader):
                images = batch['images'].to(self.device)
                encoded_texts = batch['encoded_texts'].to(self.device)
                text_lengths = batch['text_lengths']
                ground_truth_texts = batch['texts']
                
                # Forward pass
                predictions = self.model(images)
                
                # Calculate loss
                batch_size = images.size(0)
                input_lengths = torch.full(
                    size=(batch_size,),
                    fill_value=predictions.size(0),
                    dtype=torch.long
                )
                
                loss = self.criterion(predictions, encoded_texts, input_lengths, text_lengths)
                total_loss += loss.item()
                
                # Decode predictions for accuracy calculation
                predicted_texts = self.crnn_ocr.decode_predictions(predictions, input_lengths)
                
                # Calculate accuracies
                for pred_text, gt_text in zip(predicted_texts, ground_truth_texts):
                    # Word accuracy
                    if pred_text == gt_text:
                        correct_predictions += 1
                    total_predictions += 1
                    
                    # Character accuracy
                    for i in range(min(len(pred_text), len(gt_text))):
                        if pred_text[i] == gt_text[i]:
                            character_correct += 1
                        character_total += 1
                    
                    # Add remaining characters as incorrect
                    character_total += abs(len(pred_text) - len(gt_text))
        
        num_batches = len(self.val_loader)
        avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
        word_accuracy = correct_predictions / total_predictions if total_predictions > 0 else 0.0
        char_accuracy = character_correct / character_total if character_total > 0 else 0.0
        
        return {
            'val_loss': avg_loss,
            'word_accuracy': word_accuracy,
            'char_accuracy': char_accuracy
        }
    
    def train(self, progress_callback: Optional[Callable] = None) -> Dict:
        """
        Train CRNN model
        
        Args:
            progress_callback: Optional callback for training progress
            
        Returns:
            Training results dictionary
        """
        try:
            print("Starting CRNN training...")
            
            # Prepare data
            self.prepare_data()
            
            # Setup training
            self.setup_training()
            
            # Training loop
            best_val_loss = float('inf')
            best_model_path = self.output_dir / 'best_model.pth'
            
            for epoch in range(1, self.config.crnn_epochs + 1):
                print(f"\nEpoch {epoch}/{self.config.crnn_epochs}")
                
                # Train epoch
                train_metrics = self.train_epoch(epoch)
                
                # Validate epoch
                val_metrics = self.validate_epoch(epoch)
                
                # Update learning rate
                self.scheduler.step(val_metrics['val_loss'])
                
                # Combine metrics
                epoch_metrics = {**train_metrics, **val_metrics, 'epoch': epoch}
                self.training_history.append(epoch_metrics)
                
                # Print metrics
                print(f"Train Loss: {train_metrics['train_loss']:.4f}")
                print(f"Val Loss: {val_metrics['val_loss']:.4f}")
                print(f"Word Accuracy: {val_metrics['word_accuracy']:.4f}")
                print(f"Char Accuracy: {val_metrics['char_accuracy']:.4f}")
                print(f"Learning Rate: {train_metrics['learning_rate']:.6f}")
                
                # Save best model
                if val_metrics['val_loss'] < best_val_loss:
                    best_val_loss = val_metrics['val_loss']
                    self.crnn_ocr.save_model(
                        str(best_model_path),
                        optimizer=self.optimizer,
                        epoch=epoch,
                        loss=val_metrics['val_loss']
                    )
                    print(f"Best model saved with val_loss: {best_val_loss:.4f}")
                
                # Call progress callback
                if progress_callback:
                    progress_callback(epoch, self.config.crnn_epochs, epoch_metrics)
                
                # Early stopping check
                if self._should_early_stop(patience=20):
                    print(f"Early stopping triggered at epoch {epoch}")
                    break
            
            # Update config with best model path
            self.config.crnn_model_path = str(best_model_path)
            
            # Generate training report
            training_report = self.generate_training_report()
            
            print("CRNN training completed successfully!")
            print(f"Best model saved at: {best_model_path}")
            
            return {
                'success': True,
                'best_model_path': str(best_model_path),
                'training_history': self.training_history,
                'training_report': training_report
            }
            
        except Exception as e:
            error_msg = f"Error during CRNN training: {str(e)}"
            print(error_msg)
            return {
                'success': False,
                'error': error_msg
            }
    
    def _should_early_stop(self, patience: int = 20) -> bool:
        """
        Check if early stopping should be triggered
        
        Args:
            patience: Number of epochs to wait for improvement
            
        Returns:
            True if early stopping should be triggered
        """
        if len(self.training_history) < patience:
            return False
        
        # Get validation losses from recent epochs
        recent_losses = [h['val_loss'] for h in self.training_history[-patience:]]
        best_recent = min(recent_losses)
        
        # Check if there's been improvement in the last patience epochs
        if len(self.training_history) > patience:
            older_losses = [h['val_loss'] for h in self.training_history[-patience-10:-patience]]
            if older_losses:
                best_older = min(older_losses)
                if best_recent >= best_older:
                    return True
        
        return False
    
    def generate_training_report(self) -> Dict:
        """
        Generate comprehensive training report
        
        Returns:
            Training report dictionary
        """
        try:
            if not self.training_history:
                return {'error': 'No training history available'}
            
            # Calculate best metrics
            best_epoch = min(self.training_history, key=lambda x: x['val_loss'])
            
            report = {
                'training_completed': datetime.now().isoformat(),
                'total_epochs': len(self.training_history),
                'best_epoch': {
                    'epoch': best_epoch['epoch'],
                    'val_loss': best_epoch['val_loss'],
                    'word_accuracy': best_epoch['word_accuracy'],
                    'char_accuracy': best_epoch['char_accuracy']
                },
                'final_metrics': self.training_history[-1],
                'model_info': {
                    'model_type': 'CRNN',
                    'input_size': (self.config.crnn_img_height, self.config.crnn_img_width),
                    'hidden_size': self.config.crnn_hidden_size,
                    'num_characters': self.crnn_ocr.num_chars,
                    'batch_size': self.config.crnn_batch_size,
                    'learning_rate': self.config.crnn_learning_rate,
                    'device': self.device
                },
                'training_history': self.training_history
            }
            
            # Save report
            report_path = self.output_dir / 'training_report.json'
            with open(report_path, 'w') as f:
                json.dump(report, f, indent=2)
            
            return report
            
        except Exception as e:
            return {'error': str(e)}
    
    def plot_training_curves(self, save_path: Optional[str] = None) -> str:
        """
        Plot training curves
        
        Args:
            save_path: Path to save the plot
            
        Returns:
            Path to saved plot
        """
        if not self.training_history:
            raise ValueError("No training history available")
        
        try:
            # Convert history to DataFrame
            df = pd.DataFrame(self.training_history)
            
            # Create plots
            fig, axes = plt.subplots(2, 2, figsize=(15, 10))
            
            # Loss curves
            axes[0, 0].plot(df['epoch'], df['train_loss'], label='Train Loss', color='blue')
            axes[0, 0].plot(df['epoch'], df['val_loss'], label='Val Loss', color='red')
            axes[0, 0].set_title('Training and Validation Loss')
            axes[0, 0].set_xlabel('Epoch')
            axes[0, 0].set_ylabel('CTC Loss')
            axes[0, 0].legend()
            axes[0, 0].grid(True)
            
            # Accuracy curves
            axes[0, 1].plot(df['epoch'], df['word_accuracy'], label='Word Accuracy', color='green')
            axes[0, 1].plot(df['epoch'], df['char_accuracy'], label='Char Accuracy', color='orange')
            axes[0, 1].set_title('Recognition Accuracy')
            axes[0, 1].set_xlabel('Epoch')
            axes[0, 1].set_ylabel('Accuracy')
            axes[0, 1].legend()
            axes[0, 1].grid(True)
            
            # Learning rate
            axes[1, 0].plot(df['epoch'], df['learning_rate'], label='Learning Rate', color='purple')
            axes[1, 0].set_title('Learning Rate Schedule')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('Learning Rate')
            axes[1, 0].legend()
            axes[1, 0].grid(True)
            axes[1, 0].set_yscale('log')
            
            # Model performance summary
            best_idx = df['val_loss'].idxmin()
            best_metrics = df.iloc[best_idx]
            
            axes[1, 1].text(0.1, 0.8, f"Best Epoch: {best_metrics['epoch']}")
            axes[1, 1].text(0.1, 0.7, f"Best Val Loss: {best_metrics['val_loss']:.4f}")
            axes[1, 1].text(0.1, 0.6, f"Word Accuracy: {best_metrics['word_accuracy']:.4f}")
            axes[1, 1].text(0.1, 0.5, f"Char Accuracy: {best_metrics['char_accuracy']:.4f}")
            axes[1, 1].set_title('Best Model Performance')
            axes[1, 1].set_xlim(0, 1)
            axes[1, 1].set_ylim(0, 1)
            axes[1, 1].axis('off')
            
            plt.tight_layout()
            
            # Save plot
            if save_path is None:
                save_path = self.output_dir / 'training_curves.png'
            
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            print(f"Training curves saved to: {save_path}")
            return str(save_path)
            
        except Exception as e:
            print(f"Error plotting training curves: {str(e)}")
            return ""
