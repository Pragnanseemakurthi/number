"""
CRNN OCR Model for License Plate Recognition
Convolutional Recurrent Neural Network for text recognition
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2
import numpy as np
from typing import List, Dict, Tuple, Optional
from torch.nn import CTCLoss
from PIL import Image
import string

try:
    import torchvision.transforms as transforms
    TORCHVISION_AVAILABLE = True
except ImportError:
    TORCHVISION_AVAILABLE = False
    print("Warning: torchvision not available. Using basic transforms instead.")

class CRNN(nn.Module):
    """
    CRNN model for license plate text recognition
    Architecture: CNN features -> RNN sequence -> CTC loss
    """
    
    def __init__(self, img_height: int, img_width: int, num_chars: int, 
                 hidden_size: int = 256, num_layers: int = 2):
        """
        Initialize CRNN model
        
        Args:
            img_height: Input image height
            img_width: Input image width
            num_chars: Number of character classes (including blank)
            hidden_size: LSTM hidden size
            num_layers: Number of LSTM layers
        """
        super(CRNN, self).__init__()
        
        self.img_height = img_height
        self.img_width = img_width
        self.num_chars = num_chars
        self.hidden_size = hidden_size
        
        # CNN Feature Extractor
        self.cnn = nn.Sequential(
            # Conv Block 1
            nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            # Conv Block 2
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            # Conv Block 3
            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            
            # Conv Block 4
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),
            
            # Conv Block 5
            nn.Conv2d(256, 512, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            
            # Conv Block 6
            nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),
            
            # Conv Block 7
            nn.Conv2d(512, 512, kernel_size=2, stride=1, padding=0),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True)
        )
        
        # Calculate CNN output dimensions
        self.cnn_output_height = img_height // 8  # Due to pooling layers
        self.cnn_output_width = img_width // 4    # Due to pooling layers
        
        # RNN layers
        self.rnn = nn.LSTM(
            input_size=512 * self.cnn_output_height,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=0.1
        )
        
        # Output layer
        self.linear = nn.Linear(hidden_size * 2, num_chars)  # *2 for bidirectional
    
    def forward(self, x):
        """
        Forward pass
        
        Args:
            x: Input tensor [batch_size, channels, height, width]
            
        Returns:
            Output tensor [sequence_length, batch_size, num_chars]
        """
        batch_size = x.size(0)
        
        # CNN feature extraction
        conv_out = self.cnn(x)  # [batch_size, 512, H', W']
        
        # Reshape for RNN: [batch_size, sequence_length, features]
        b, c, h, w = conv_out.size()
        conv_out = conv_out.permute(0, 3, 1, 2)  # [batch_size, W', 512, H']
        conv_out = conv_out.contiguous().view(batch_size, w, c * h)
        
        # RNN processing
        rnn_out, _ = self.rnn(conv_out)  # [batch_size, sequence_length, hidden_size*2]
        
        # Output layer
        output = self.linear(rnn_out)  # [batch_size, sequence_length, num_chars]
        
        # Transpose for CTC loss: [sequence_length, batch_size, num_chars]
        output = output.permute(1, 0, 2)
        
        return F.log_softmax(output, dim=2)

class CRNNOCR:
    """
    CRNN OCR wrapper for license plate text recognition
    """
    
    def __init__(self, img_height: int = 64, img_width: int = 256, device: Optional[str] = None):
        """
        Initialize CRNN OCR
        
        Args:
            img_height: Input image height
            img_width: Input image width
            device: Device to run on
        """
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.img_height = img_height
        self.img_width = img_width
        
        # Character set for Chinese license plates
        self.provinces = ["皖", "沪", "津", "渝", "冀", "晋", "蒙", "辽", "吉", "黑",
                         "苏", "浙", "皖", "闽", "赣", "鲁", "豫", "鄂", "湘", "粤",
                         "桂", "琼", "川", "贵", "云", "藏", "陕", "甘", "青", "宁", "新"]
        
        self.characters = (
            list(string.digits) + 
            list(string.ascii_uppercase) + 
            self.provinces + 
            ['<BLANK>']  # CTC blank token
        )
        
        self.char_to_idx = {char: idx for idx, char in enumerate(self.characters)}
        self.idx_to_char = {idx: char for idx, char in enumerate(self.characters)}
        self.num_chars = len(self.characters)
        
        # Model
        self.model = None
        
        # Image preprocessing
        if TORCHVISION_AVAILABLE:
            self.transform = transforms.Compose([
                transforms.Resize((img_height, img_width)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
        else:
            # Fallback: use manual preprocessing
            self.transform = None
    
    def build_model(self, hidden_size: int = 256, num_layers: int = 2) -> CRNN:
        """
        Build CRNN model
        
        Args:
            hidden_size: LSTM hidden size
            num_layers: Number of LSTM layers
            
        Returns:
            CRNN model instance
        """
        self.model = CRNN(
            img_height=self.img_height,
            img_width=self.img_width,
            num_chars=self.num_chars,
            hidden_size=hidden_size,
            num_layers=num_layers
        ).to(self.device)
        
        return self.model
    
    def load_model(self, model_path: str):
        """
        Load trained model
        
        Args:
            model_path: Path to model weights
        """
        if self.model is None:
            self.build_model()
        
        try:
            checkpoint = torch.load(model_path, map_location=self.device)
            if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                self.model.load_state_dict(checkpoint['model_state_dict'])
            else:
                self.model.load_state_dict(checkpoint)
            
            self.model.eval()
            print(f"Loaded CRNN model from {model_path}")
            
        except Exception as e:
            print(f"Error loading model: {str(e)}")
    
    def save_model(self, model_path: str, optimizer=None, epoch=None, loss=None):
        """
        Save model checkpoint
        
        Args:
            model_path: Path to save model
            optimizer: Optimizer state (optional)
            epoch: Current epoch (optional)
            loss: Current loss (optional)
        """
        if self.model is None:
            raise ValueError("No model to save")
        
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'num_chars': self.num_chars,
            'characters': self.characters,
            'img_height': self.img_height,
            'img_width': self.img_width
        }
        
        if optimizer is not None:
            checkpoint['optimizer_state_dict'] = optimizer.state_dict()
        if epoch is not None:
            checkpoint['epoch'] = epoch
        if loss is not None:
            checkpoint['loss'] = loss
        
        torch.save(checkpoint, model_path)
        print(f"Saved model to {model_path}")
    
    def preprocess_image(self, image: np.ndarray) -> torch.Tensor:
        """
        Preprocess image for CRNN input
        
        Args:
            image: Input image as numpy array
            
        Returns:
            Preprocessed tensor
        """
        # Convert BGR to RGB if necessary
        if len(image.shape) == 3 and image.shape[2] == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        if TORCHVISION_AVAILABLE and self.transform is not None:
            # Convert to PIL Image
            pil_image = Image.fromarray(image)
            
            # Apply transforms
            tensor = self.transform(pil_image)
            
            # Add batch dimension
            tensor = tensor.unsqueeze(0).to(self.device)
        else:
            # Manual preprocessing without torchvision
            # Resize image
            resized = cv2.resize(image, (self.img_width, self.img_height))
            
            # Normalize to [0, 1]
            normalized = resized.astype(np.float32) / 255.0
            
            # Apply normalization
            mean = np.array([0.485, 0.456, 0.406])
            std = np.array([0.229, 0.224, 0.225])
            normalized = (normalized - mean) / std
            
            # Convert to tensor [C, H, W]
            tensor = torch.from_numpy(normalized.transpose(2, 0, 1)).float()
            
            # Add batch dimension
            tensor = tensor.unsqueeze(0).to(self.device)
        
        return tensor
    
    def decode_predictions(self, predictions: torch.Tensor, input_lengths: torch.Tensor) -> List[str]:
        """
        Decode CTC predictions to text
        
        Args:
            predictions: Model predictions [seq_len, batch_size, num_chars]
            input_lengths: Input sequence lengths
            
        Returns:
            List of decoded text strings
        """
        batch_size = predictions.size(1)
        decoded_texts = []
        
        for batch_idx in range(batch_size):
            # Get predictions for this batch item
            pred = predictions[:, batch_idx, :]  # [seq_len, num_chars]
            
            # Get most likely character at each time step
            _, max_indices = torch.max(pred, dim=1)  # [seq_len]
            max_indices = max_indices.cpu().numpy()
            
            # CTC decoding: remove blanks and consecutive duplicates
            decoded_chars = []
            prev_char = None
            blank_idx = self.num_chars - 1  # Blank is last character
            
            for char_idx in max_indices:
                if char_idx != blank_idx and char_idx != prev_char:
                    if char_idx in self.idx_to_char:
                        decoded_chars.append(self.idx_to_char[char_idx])
                prev_char = char_idx
            
            decoded_text = ''.join(decoded_chars)
            decoded_texts.append(decoded_text)
        
        return decoded_texts
    
    def predict(self, images: List[np.ndarray], return_confidence: bool = True) -> List[Dict]:
        """
        Predict text from license plate images
        
        Args:
            images: List of license plate images
            return_confidence: Whether to return confidence scores
            
        Returns:
            List of prediction dictionaries
        """
        if self.model is None:
            raise ValueError("Model not loaded")
        
        results = []
        
        with torch.no_grad():
            for image in images:
                try:
                    # Preprocess image
                    input_tensor = self.preprocess_image(image)
                    
                    # Get model prediction
                    predictions = self.model(input_tensor)  # [seq_len, 1, num_chars]
                    
                    # Calculate sequence length (width after CNN)
                    seq_len = predictions.size(0)
                    input_lengths = torch.tensor([seq_len], dtype=torch.long)
                    
                    # Decode prediction
                    decoded_texts = self.decode_predictions(predictions, input_lengths)
                    predicted_text = decoded_texts[0] if decoded_texts else ""
                    
                    # Calculate confidence (average of max probabilities)
                    confidence = 0.0
                    if return_confidence:
                        max_probs = F.softmax(predictions, dim=2).max(dim=2)[0]  # [seq_len, 1]
                        confidence = float(max_probs.mean().cpu())
                    
                    results.append({
                        'text': predicted_text,
                        'confidence': confidence,
                        'raw_predictions': predictions.cpu().numpy() if return_confidence else None
                    })
                    
                except Exception as e:
                    print(f"Error predicting text: {str(e)}")
                    results.append({
                        'text': "",
                        'confidence': 0.0,
                        'raw_predictions': None
                    })
        
        return results
    
    def encode_text(self, text: str) -> List[int]:
        """
        Encode text to character indices
        
        Args:
            text: Text string to encode
            
        Returns:
            List of character indices
        """
        indices = []
        for char in text:
            if char in self.char_to_idx:
                indices.append(self.char_to_idx[char])
            # Skip unknown characters
        return indices
    
    def decode_indices(self, indices: List[int]) -> str:
        """
        Decode character indices to text
        
        Args:
            indices: List of character indices
            
        Returns:
            Decoded text string
        """
        text = ""
        for idx in indices:
            if idx in self.idx_to_char and idx != self.num_chars - 1:  # Skip blank
                text += self.idx_to_char[idx]
        return text
    
    def get_model_info(self) -> Dict:
        """
        Get model information
        
        Returns:
            Dictionary with model information
        """
        info = {
            'model_type': 'CRNN',
            'input_size': (self.img_height, self.img_width),
            'num_characters': self.num_chars,
            'character_set': self.characters,
            'device': self.device,
            'model_loaded': self.model is not None
        }
        
        if self.model is not None:
            info['num_parameters'] = sum(p.numel() for p in self.model.parameters())
        
        return info
