"""
Configuration Settings for License Plate Recognition System
Centralized configuration management for all system components
"""

import os
from pathlib import Path
from typing import Optional
import torch

class Config:
    """
    Configuration class for ALPR system
    Contains all configurable parameters for dataset, models, and training
    """
    
    def __init__(self):
        """Initialize configuration with default values"""
        
        # Base directories
        self.base_dir = Path(".")
        self.output_dir = self.base_dir / "runs"
        self.processed_data_dir = self.base_dir / "processed_data"
        self.models_dir = self.base_dir / "models" / "saved"
        
        # Create directories if they don't exist
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.processed_data_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        
        # Device configuration
        self.device = self._get_device()
        
        # Dataset configuration
        self.dataset_path = "./data/CCPD_Weather"
        self.img_size = 640
        self.train_split = 0.8
        self.augment = True
        
        # YOLO Detection Model Configuration
        self.yolo_model_name = "yolov8n.pt"  # nano, small, medium, large, x
        self.yolo_model_path = str(self.models_dir / "yolo_best.pt")
        self.yolo_epochs = 100
        self.yolo_batch_size = 16
        self.yolo_img_size = 640
        self.yolo_learning_rate = 0.001
        self.yolo_patience = 20
        self.yolo_workers = 4
        self.yolo_conf_threshold = 0.5
        self.yolo_iou_threshold = 0.45
        self.yolo_max_detections = 10
        
        # CRNN OCR Model Configuration
        self.crnn_model_path = str(self.models_dir / "crnn_best.pth")
        self.crnn_epochs = 200
        self.crnn_batch_size = 32
        self.crnn_img_height = 64
        self.crnn_img_width = 256
        self.crnn_hidden_size = 256
        self.crnn_num_layers = 2
        self.crnn_learning_rate = 0.0005
        self.crnn_patience = 30
        
        # Inference Configuration
        self.inference_conf_threshold = 0.5
        self.inference_iou_threshold = 0.45
        self.min_plate_width = 50
        self.min_plate_height = 20
        self.max_detections_per_image = 10
        
        # Evaluation Configuration
        self.eval_iou_threshold = 0.5
        self.eval_conf_threshold = 0.5
        
        # Visualization Configuration
        self.vis_bbox_thickness = 2
        self.vis_text_scale = 0.6
        self.vis_colors = [
            (255, 0, 0),    # Red
            (0, 255, 0),    # Green
            (0, 0, 255),    # Blue
            (255, 255, 0),  # Yellow
            (255, 0, 255),  # Magenta
            (0, 255, 255),  # Cyan
            (128, 0, 128),  # Purple
            (255, 165, 0),  # Orange
        ]
        
        # Logging Configuration
        self.log_level = "INFO"
        self.log_dir = self.output_dir / "logs"
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        # Environment variables override
        self._load_from_environment()
        
        # Character set configuration
        self._setup_character_sets()
    
    def _get_device(self) -> str:
        """
        Automatically detect the best available device
        
        Returns:
            Device string ('cuda', 'mps', or 'cpu')
        """
        if torch.cuda.is_available():
            return "cuda"
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            return "mps"
        else:
            return "cpu"
    
    def _load_from_environment(self):
        """Load configuration from environment variables"""
        
        # Dataset configuration
        if os.getenv("DATASET_PATH"):
            self.dataset_path = os.getenv("DATASET_PATH")
        
        if os.getenv("DEVICE"):
            self.device = os.getenv("DEVICE")
        
        # YOLO configuration
        if os.getenv("YOLO_EPOCHS"):
            self.yolo_epochs = int(os.getenv("YOLO_EPOCHS"))
        
        if os.getenv("YOLO_BATCH_SIZE"):
            self.yolo_batch_size = int(os.getenv("YOLO_BATCH_SIZE"))
        
        if os.getenv("YOLO_LEARNING_RATE"):
            self.yolo_learning_rate = float(os.getenv("YOLO_LEARNING_RATE"))
        
        if os.getenv("YOLO_MODEL_PATH"):
            self.yolo_model_path = os.getenv("YOLO_MODEL_PATH")
        
        # CRNN configuration
        if os.getenv("CRNN_EPOCHS"):
            self.crnn_epochs = int(os.getenv("CRNN_EPOCHS"))
        
        if os.getenv("CRNN_BATCH_SIZE"):
            self.crnn_batch_size = int(os.getenv("CRNN_BATCH_SIZE"))
        
        if os.getenv("CRNN_LEARNING_RATE"):
            self.crnn_learning_rate = float(os.getenv("CRNN_LEARNING_RATE"))
        
        if os.getenv("CRNN_MODEL_PATH"):
            self.crnn_model_path = os.getenv("CRNN_MODEL_PATH")
        
        # Image size configuration
        if os.getenv("IMG_SIZE"):
            self.img_size = int(os.getenv("IMG_SIZE"))
            self.yolo_img_size = self.img_size
        
        if os.getenv("CRNN_IMG_HEIGHT"):
            self.crnn_img_height = int(os.getenv("CRNN_IMG_HEIGHT"))
        
        if os.getenv("CRNN_IMG_WIDTH"):
            self.crnn_img_width = int(os.getenv("CRNN_IMG_WIDTH"))
    
    def _setup_character_sets(self):
        """Setup character sets for license plate recognition"""
        
        # Chinese provinces
        self.provinces = [
            "皖", "沪", "津", "渝", "冀", "晋", "蒙", "辽", "吉", "黑",
            "苏", "浙", "皖", "闽", "赣", "鲁", "豫", "鄂", "湘", "粤",
            "桂", "琼", "川", "贵", "云", "藏", "陕", "甘", "青", "宁", "新"
        ]
        
        # Alphabets (excluding I and O to avoid confusion)
        self.alphabets = [
            'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'J', 'K',
            'L', 'M', 'N', 'P', 'Q', 'R', 'S', 'T', 'U', 'V',
            'W', 'X', 'Y', 'Z'
        ]
        
        # Numbers and letters for license plate digits
        self.ads = [
            'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'J', 'K',
            'L', 'M', 'N', 'P', 'Q', 'R', 'S', 'T', 'U', 'V',
            'W', 'X', 'Y', 'Z', '0', '1', '2', '3', '4', '5',
            '6', '7', '8', '9'
        ]
        
        # Complete character set for OCR
        self.character_set = list(set(self.provinces + self.alphabets + self.ads + ['<BLANK>']))
        self.num_characters = len(self.character_set)
    
    def update_model_paths(self, yolo_path: Optional[str] = None, crnn_path: Optional[str] = None):
        """
        Update model paths
        
        Args:
            yolo_path: Path to YOLO model
            crnn_path: Path to CRNN model
        """
        if yolo_path:
            self.yolo_model_path = yolo_path
        
        if crnn_path:
            self.crnn_model_path = crnn_path
    
    def get_yolo_config(self) -> dict:
        """
        Get YOLO-specific configuration
        
        Returns:
            Dictionary with YOLO configuration
        """
        return {
            'model_name': self.yolo_model_name,
            'model_path': self.yolo_model_path,
            'epochs': self.yolo_epochs,
            'batch_size': self.yolo_batch_size,
            'img_size': self.yolo_img_size,
            'learning_rate': self.yolo_learning_rate,
            'patience': self.yolo_patience,
            'workers': self.yolo_workers,
            'conf_threshold': self.yolo_conf_threshold,
            'iou_threshold': self.yolo_iou_threshold,
            'max_detections': self.yolo_max_detections,
            'device': self.device
        }
    
    def get_crnn_config(self) -> dict:
        """
        Get CRNN-specific configuration
        
        Returns:
            Dictionary with CRNN configuration
        """
        return {
            'model_path': self.crnn_model_path,
            'epochs': self.crnn_epochs,
            'batch_size': self.crnn_batch_size,
            'img_height': self.crnn_img_height,
            'img_width': self.crnn_img_width,
            'hidden_size': self.crnn_hidden_size,
            'num_layers': self.crnn_num_layers,
            'learning_rate': self.crnn_learning_rate,
            'patience': self.crnn_patience,
            'character_set': self.character_set,
            'num_characters': self.num_characters,
            'device': self.device
        }
    
    def get_inference_config(self) -> dict:
        """
        Get inference-specific configuration
        
        Returns:
            Dictionary with inference configuration
        """
        return {
            'conf_threshold': self.inference_conf_threshold,
            'iou_threshold': self.inference_iou_threshold,
            'min_plate_width': self.min_plate_width,
            'min_plate_height': self.min_plate_height,
            'max_detections': self.max_detections_per_image,
            'device': self.device
        }
    
    def validate_config(self) -> bool:
        """
        Validate configuration settings
        
        Returns:
            True if configuration is valid, False otherwise
        """
        try:
            # Check required directories exist
            if not Path(self.dataset_path).exists():
                print(f"Warning: Dataset path does not exist: {self.dataset_path}")
            
            # Validate device
            if self.device not in ['cpu', 'cuda', 'mps']:
                print(f"Warning: Invalid device: {self.device}")
                return False
            
            # Validate numeric parameters
            if self.yolo_batch_size <= 0 or self.crnn_batch_size <= 0:
                print("Error: Batch size must be positive")
                return False
            
            if self.yolo_learning_rate <= 0 or self.crnn_learning_rate <= 0:
                print("Error: Learning rate must be positive")
                return False
            
            if self.yolo_epochs <= 0 or self.crnn_epochs <= 0:
                print("Error: Number of epochs must be positive")
                return False
            
            if self.img_size <= 0 or self.crnn_img_height <= 0 or self.crnn_img_width <= 0:
                print("Error: Image dimensions must be positive")
                return False
            
            # Validate thresholds
            if not (0 <= self.yolo_conf_threshold <= 1):
                print("Error: YOLO confidence threshold must be between 0 and 1")
                return False
            
            if not (0 <= self.yolo_iou_threshold <= 1):
                print("Error: YOLO IoU threshold must be between 0 and 1")
                return False
            
            if not (0 <= self.train_split <= 1):
                print("Error: Train split must be between 0 and 1")
                return False
            
            return True
            
        except Exception as e:
            print(f"Error validating configuration: {str(e)}")
            return False
    
    def save_config(self, file_path: str):
        """
        Save configuration to file
        
        Args:
            file_path: Path to save configuration
        """
        import json
        
        config_dict = {
            # Base configuration
            'base_dir': str(self.base_dir),
            'output_dir': str(self.output_dir),
            'processed_data_dir': str(self.processed_data_dir),
            'models_dir': str(self.models_dir),
            'device': self.device,
            
            # Dataset configuration
            'dataset_path': self.dataset_path,
            'img_size': self.img_size,
            'train_split': self.train_split,
            'augment': self.augment,
            
            # YOLO configuration
            'yolo': self.get_yolo_config(),
            
            # CRNN configuration
            'crnn': self.get_crnn_config(),
            
            # Inference configuration
            'inference': self.get_inference_config(),
            
            # Character sets
            'character_sets': {
                'provinces': self.provinces,
                'alphabets': self.alphabets,
                'ads': self.ads,
                'character_set': self.character_set,
                'num_characters': self.num_characters
            }
        }
        
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(config_dict, f, indent=2, ensure_ascii=False)
        
        print(f"Configuration saved to {file_path}")
    
    def load_config(self, file_path: str):
        """
        Load configuration from file
        
        Args:
            file_path: Path to load configuration from
        """
        import json
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                config_dict = json.load(f)
            
            # Load base configuration
            if 'dataset_path' in config_dict:
                self.dataset_path = config_dict['dataset_path']
            
            if 'device' in config_dict:
                self.device = config_dict['device']
            
            if 'img_size' in config_dict:
                self.img_size = config_dict['img_size']
            
            if 'train_split' in config_dict:
                self.train_split = config_dict['train_split']
            
            # Load YOLO configuration
            if 'yolo' in config_dict:
                yolo_config = config_dict['yolo']
                for key, value in yolo_config.items():
                    if hasattr(self, f'yolo_{key}'):
                        setattr(self, f'yolo_{key}', value)
            
            # Load CRNN configuration
            if 'crnn' in config_dict:
                crnn_config = config_dict['crnn']
                for key, value in crnn_config.items():
                    if hasattr(self, f'crnn_{key}'):
                        setattr(self, f'crnn_{key}', value)
            
            # Load character sets if available
            if 'character_sets' in config_dict:
                char_sets = config_dict['character_sets']
                if 'provinces' in char_sets:
                    self.provinces = char_sets['provinces']
                if 'alphabets' in char_sets:
                    self.alphabets = char_sets['alphabets']
                if 'ads' in char_sets:
                    self.ads = char_sets['ads']
                if 'character_set' in char_sets:
                    self.character_set = char_sets['character_set']
                if 'num_characters' in char_sets:
                    self.num_characters = char_sets['num_characters']
            
            print(f"Configuration loaded from {file_path}")
            
        except Exception as e:
            print(f"Error loading configuration: {str(e)}")
    
    def __str__(self) -> str:
        """String representation of configuration"""
        return f"""
        ALPR System Configuration
        ========================
        
        Device: {self.device}
        Dataset Path: {self.dataset_path}
        Output Directory: {self.output_dir}
        
        YOLO Configuration:
        - Model: {self.yolo_model_name}
        - Epochs: {self.yolo_epochs}
        - Batch Size: {self.yolo_batch_size}
        - Image Size: {self.yolo_img_size}
        - Learning Rate: {self.yolo_learning_rate}
        
        CRNN Configuration:
        - Epochs: {self.crnn_epochs}
        - Batch Size: {self.crnn_batch_size}
        - Image Size: {self.crnn_img_width}x{self.crnn_img_height}
        - Hidden Size: {self.crnn_hidden_size}
        - Learning Rate: {self.crnn_learning_rate}
        
        Character Set Size: {self.num_characters}
        """

# Global configuration instance
config = Config()

