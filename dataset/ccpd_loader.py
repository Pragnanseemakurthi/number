"""
CCPD Dataset Loader and Preprocessor
Handles loading, parsing, and preprocessing of CCPD_Weather dataset
"""

import os
import cv2
import numpy as np
import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import random
from PIL import Image
import albumentations as A
from sklearn.model_selection import train_test_split

class CCPDDataLoader:
    """
    Loader for CCPD (Chinese City Parking Dataset) Weather dataset
    Handles annotation parsing and data preprocessing for ALPR training
    """
    
    def __init__(self, dataset_path: str):
        """
        Initialize the CCPD dataset loader
        
        Args:
            dataset_path: Path to the CCPD_Weather dataset directory
        """
        self.dataset_path = Path(dataset_path)
        self.images_path = self.dataset_path
        self.annotations = []
        self.train_data = []
        self.val_data = []
        
        # CCPD character mappings
        self.provinces = ["皖", "沪", "津", "渝", "冀", "晋", "蒙", "辽", "吉", "黑",
                         "苏", "浙", "皖", "闽", "赣", "鲁", "豫", "鄂", "湘", "粤",
                         "桂", "琼", "川", "贵", "云", "藏", "陕", "甘", "青", "宁", "新"]
        
        self.alphabets = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'J', 'K',
                         'L', 'M', 'N', 'P', 'Q', 'R', 'S', 'T', 'U', 'V',
                         'W', 'X', 'Y', 'Z']
        
        self.ads = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'J', 'K',
                    'L', 'M', 'N', 'P', 'Q', 'R', 'S', 'T', 'U', 'V',
                    'W', 'X', 'Y', 'Z', '0', '1', '2', '3', '4', '5',
                    '6', '7', '8', '9']
        
        # Data augmentation pipeline
        self.augment_pipeline = A.Compose([
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
            A.HueSaturationValue(hue_shift_limit=20, sat_shift_limit=30, val_shift_limit=20, p=0.5),
            A.GaussianBlur(blur_limit=3, p=0.3),
            A.GaussNoise(var_limit=(10.0, 50.0), p=0.3),
            A.RandomGamma(gamma_limit=(80, 120), p=0.3),
            A.MotionBlur(blur_limit=3, p=0.2),
        ], bbox_params=A.BboxParams(format='pascal_voc', label_fields=['class_labels']))
    
    def parse_filename(self, filename: str) -> Optional[Dict]:
        """
        Parse CCPD filename to extract annotation information
        CCPD format: area-agent-weather-timestamp_bbox_label.jpg
        
        Args:
            filename: CCPD image filename
            
        Returns:
            Dictionary containing parsed annotation data or None if parsing fails
        """
        try:
            # Remove extension
            name = filename.replace('.jpg', '').replace('.png', '')
            
            # Split by underscores and dashes
            parts = name.split('-')
            if len(parts) < 4:
                return None
            
            # Extract basic info
            area = parts[0]
            agent = parts[1] if len(parts) > 1 else ""
            weather = parts[2] if len(parts) > 2 else ""
            
            # The last part contains bbox and label info
            last_part = parts[-1]
            bbox_label_parts = last_part.split('_')
            
            if len(bbox_label_parts) < 2:
                return None
            
            # Extract bounding box coordinates
            bbox_str = bbox_label_parts[0]
            bbox_coords = bbox_str.split('&')
            
            if len(bbox_coords) == 4:
                x1, y1, x2, y2 = map(int, bbox_coords)
                bbox = [x1, y1, x2, y2]
            else:
                return None
            
            # Extract license plate text
            label_str = bbox_label_parts[1] if len(bbox_label_parts) > 1 else ""
            plate_text = self.decode_label(label_str)
            
            return {
                'filename': filename,
                'area': area,
                'agent': agent,
                'weather': weather,
                'bbox': bbox,
                'plate_text': plate_text,
                'label_encoded': label_str
            }
            
        except Exception as e:
            print(f"Error parsing filename {filename}: {str(e)}")
            return None
    
    def decode_label(self, label_str: str) -> str:
        """
        Decode CCPD label string to readable license plate text
        
        Args:
            label_str: Encoded label string from filename
            
        Returns:
            Decoded license plate text
        """
        try:
            if not label_str:
                return ""
            
            # Split label by delimiter (usually underscore or dash)
            parts = label_str.split('-')
            if len(parts) < 7:  # Province + letter + 5 digits/letters
                return label_str  # Return as-is if format is unexpected
            
            plate_chars = []
            
            # First character is province (index into provinces list)
            if parts[0].isdigit() and int(parts[0]) < len(self.provinces):
                plate_chars.append(self.provinces[int(parts[0])])
            
            # Second character is alphabet (index into alphabets list)
            if len(parts) > 1 and parts[1].isdigit() and int(parts[1]) < len(self.alphabets):
                plate_chars.append(self.alphabets[int(parts[1])])
            
            # Remaining 5 characters are from ads list
            for i in range(2, min(7, len(parts))):
                if parts[i].isdigit() and int(parts[i]) < len(self.ads):
                    plate_chars.append(self.ads[int(parts[i])])
            
            return ''.join(plate_chars)
            
        except Exception:
            return label_str  # Return original if decoding fails
    
    def load_annotations(self) -> List[Dict]:
        """
        Load and parse all annotations from dataset
        
        Returns:
            List of annotation dictionaries
        """
        annotations = []
        
        if not self.images_path.exists():
            raise ValueError(f"Dataset path does not exist: {self.images_path}")
        
        # Get all image files
        image_extensions = ['.jpg', '.jpeg', '.png']
        image_files = []
        
        for ext in image_extensions:
            image_files.extend(list(self.images_path.glob(f"*{ext}")))
            image_files.extend(list(self.images_path.glob(f"*{ext.upper()}")))
        
        print(f"Found {len(image_files)} image files")
        
        # Parse annotations from filenames
        for img_path in image_files:
            annotation = self.parse_filename(img_path.name)
            if annotation:
                annotation['image_path'] = str(img_path)
                annotations.append(annotation)
        
        print(f"Successfully parsed {len(annotations)} annotations")
        self.annotations = annotations
        return annotations
    
    def get_dataset_info(self) -> Dict:
        """
        Get dataset statistics and information
        
        Returns:
            Dictionary containing dataset information
        """
        if not self.annotations:
            self.load_annotations()
        
        total_images = len(self.annotations)
        
        # Weather distribution
        weather_counts = {}
        for ann in self.annotations:
            weather = ann.get('weather', 'unknown')
            weather_counts[weather] = weather_counts.get(weather, 0) + 1
        
        # Character distribution
        char_counts = {}
        for ann in self.annotations:
            plate_text = ann.get('plate_text', '')
            for char in plate_text:
                char_counts[char] = char_counts.get(char, 0) + 1
        
        return {
            'total_images': total_images,
            'train_images': len(self.train_data),
            'val_images': len(self.val_data),
            'weather_distribution': weather_counts,
            'character_distribution': char_counts,
            'unique_characters': len(char_counts),
            'avg_plate_length': np.mean([len(ann.get('plate_text', '')) for ann in self.annotations])
        }
    
    def get_sample_images(self, num_samples: int = 5) -> List[Tuple[str, Dict]]:
        """
        Get random sample images with annotations
        
        Args:
            num_samples: Number of sample images to return
            
        Returns:
            List of (image_path, annotation) tuples
        """
        if not self.annotations:
            self.load_annotations()
        
        if len(self.annotations) == 0:
            return []
        
        sample_annotations = random.sample(self.annotations, min(num_samples, len(self.annotations)))
        return [(ann['image_path'], ann) for ann in sample_annotations]
    
    def split_dataset(self, train_split: float = 0.8, random_state: int = 42) -> Tuple[List[Dict], List[Dict]]:
        """
        Split dataset into train and validation sets
        
        Args:
            train_split: Proportion of data for training
            random_state: Random seed for reproducibility
            
        Returns:
            Tuple of (train_data, val_data)
        """
        if not self.annotations:
            self.load_annotations()
        
        train_data, val_data = train_test_split(
            self.annotations,
            train_size=train_split,
            random_state=random_state,
            stratify=None  # Could stratify by weather if needed
        )
        
        self.train_data = train_data
        self.val_data = val_data
        
        return train_data, val_data
    
    def preprocess_dataset(self, img_size: int = 640, train_split: float = 0.8, augment: bool = True):
        """
        Preprocess dataset for training
        
        Args:
            img_size: Target image size for resizing
            train_split: Training data proportion
            augment: Whether to apply data augmentation
        """
        # Load annotations if not already loaded
        if not self.annotations:
            self.load_annotations()
        
        # Split dataset
        self.split_dataset(train_split)
        
        # Create output directories
        output_dir = Path("./processed_data")
        output_dir.mkdir(exist_ok=True)
        
        (output_dir / "images" / "train").mkdir(parents=True, exist_ok=True)
        (output_dir / "images" / "val").mkdir(parents=True, exist_ok=True)
        (output_dir / "labels" / "train").mkdir(parents=True, exist_ok=True)
        (output_dir / "labels" / "val").mkdir(parents=True, exist_ok=True)
        (output_dir / "cropped_plates" / "train").mkdir(parents=True, exist_ok=True)
        (output_dir / "cropped_plates" / "val").mkdir(parents=True, exist_ok=True)
        
        # Process training data
        self._process_split(self.train_data, "train", output_dir, img_size, augment)
        
        # Process validation data
        self._process_split(self.val_data, "val", output_dir, img_size, False)
        
        # Save dataset configuration
        config = {
            'img_size': img_size,
            'train_split': train_split,
            'num_classes': 1,  # License plate class
            'class_names': ['license_plate'],
            'character_set': list(set(''.join([ann.get('plate_text', '') for ann in self.annotations]))),
            'dataset_info': self.get_dataset_info()
        }
        
        with open(output_dir / "dataset_config.json", 'w', encoding='utf-8') as f:
            json.dump(config, f, indent=2, ensure_ascii=False)
        
        print("Dataset preprocessing completed!")
    
    def _process_split(self, data: List[Dict], split: str, output_dir: Path, img_size: int, augment: bool):
        """
        Process a data split (train/val)
        
        Args:
            data: Data split to process
            split: Split name ('train' or 'val')
            output_dir: Output directory path
            img_size: Target image size
            augment: Whether to apply augmentation
        """
        for i, annotation in enumerate(data):
            try:
                # Load image
                img_path = annotation['image_path']
                image = cv2.imread(img_path)
                
                if image is None:
                    print(f"Could not load image: {img_path}")
                    continue
                
                h, w = image.shape[:2]
                bbox = annotation['bbox']
                plate_text = annotation.get('plate_text', '')
                
                # Normalize bbox coordinates
                x1, y1, x2, y2 = bbox
                x_center = (x1 + x2) / 2 / w
                y_center = (y1 + y2) / 2 / h
                bbox_w = (x2 - x1) / w
                bbox_h = (y2 - y1) / h
                
                # Apply augmentation if enabled and for training split
                if augment and split == "train":
                    try:
                        augmented = self.augment_pipeline(
                            image=image,
                            bboxes=[[x1, y1, x2, y2]],
                            class_labels=[0]
                        )
                        image = augmented['image']
                        if augmented['bboxes']:
                            x1, y1, x2, y2 = augmented['bboxes'][0]
                    except:
                        pass  # Use original if augmentation fails
                
                # Resize image
                image_resized = cv2.resize(image, (img_size, img_size))
                
                # Save processed image
                img_filename = f"{split}_{i:06d}.jpg"
                img_output_path = output_dir / "images" / split / img_filename
                cv2.imwrite(str(img_output_path), image_resized)
                
                # Save YOLO format label
                label_filename = f"{split}_{i:06d}.txt"
                label_output_path = output_dir / "labels" / split / label_filename
                
                with open(label_output_path, 'w') as f:
                    f.write(f"0 {x_center:.6f} {y_center:.6f} {bbox_w:.6f} {bbox_h:.6f}\n")
                
                # Extract and save cropped license plate for OCR training
                try:
                    # Scale bbox to resized image
                    scale_x = img_size / w
                    scale_y = img_size / h
                    
                    x1_scaled = int(x1 * scale_x)
                    y1_scaled = int(y1 * scale_y)
                    x2_scaled = int(x2 * scale_x)
                    y2_scaled = int(y2 * scale_y)
                    
                    # Ensure coordinates are within bounds
                    x1_scaled = max(0, min(x1_scaled, img_size))
                    y1_scaled = max(0, min(y1_scaled, img_size))
                    x2_scaled = max(0, min(x2_scaled, img_size))
                    y2_scaled = max(0, min(y2_scaled, img_size))
                    
                    if x2_scaled > x1_scaled and y2_scaled > y1_scaled:
                        cropped_plate = image_resized[y1_scaled:y2_scaled, x1_scaled:x2_scaled]
                        
                        if cropped_plate.size > 0:
                            # Resize cropped plate to standard OCR input size
                            plate_resized = cv2.resize(cropped_plate, (256, 64))
                            
                            # Save cropped plate with text annotation
                            plate_filename = f"{split}_{i:06d}_{plate_text}.jpg"
                            plate_output_path = output_dir / "cropped_plates" / split / plate_filename
                            cv2.imwrite(str(plate_output_path), plate_resized)
                
                except Exception as e:
                    print(f"Error processing cropped plate for image {i}: {str(e)}")
                
            except Exception as e:
                print(f"Error processing image {i}: {str(e)}")
                continue
        
        print(f"Processed {len(data)} images for {split} split")
