import streamlit as st
import torch
import cv2
import numpy as np
from PIL import Image
import os
import json
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

# Check for ultralytics availability
try:
    from ultralytics import YOLO
    ULTRALYTICS_AVAILABLE = True
except ImportError:
    ULTRALYTICS_AVAILABLE = False

from dataset.ccpd_loader import CCPDDataLoader
from models.yolo_detector import YOLODetector
from models.crnn_ocr import CRNNOCR
from training.train_yolo import YOLOTrainer
from training.train_crnn import CRNNTrainer
from inference.pipeline import LicensePlateRecognitionPipeline
from utils.evaluation import ModelEvaluator
from utils.visualization import ResultVisualizer
from config.settings import Config

# Initialize session state
if 'pipeline' not in st.session_state:
    st.session_state.pipeline = None
if 'models_loaded' not in st.session_state:
    st.session_state.models_loaded = False

def initialize_pipeline():
    """Initialize the license plate recognition pipeline"""
    try:
        config = Config()
        pipeline = LicensePlateRecognitionPipeline(config)
        
        # Check if models exist
        yolo_path = config.yolo_model_path
        crnn_path = config.crnn_model_path
        
        if os.path.exists(yolo_path) and os.path.exists(crnn_path):
            pipeline.load_models()
            st.session_state.models_loaded = True
            return pipeline
        else:
            st.warning("Pre-trained models not found. Please train models first.")
            return pipeline
    except Exception as e:
        st.error(f"Error initializing pipeline: {str(e)}")
        return None

def main():
    st.title("🚗 License Plate Recognition System")
    st.markdown("**CCPD_Weather Dataset - YOLOv8 + CRNN Pipeline**")
    
    # Platform compatibility warning
    if not ULTRALYTICS_AVAILABLE:
        st.warning("""
        ⚠️ **Platform Limitation**: The ultralytics library (YOLOv8) is not available on this platform (ARM64 Linux).
        
        **What this means:**
        - YOLOv8 model training and detection features are disabled
        - You can still explore the codebase, UI, and system architecture
        - CRNN OCR model may work independently if you have pre-cropped license plates
        - For full functionality, this application needs to run on x86_64 Linux, Windows, or macOS
        
        **Available features:**
        - ✅ View system architecture and code structure
        - ✅ Understand the dataset format (CCPD_Weather)
        - ✅ Explore CRNN OCR model (if trained separately)
        - ❌ YOLOv8 detection model training
        - ❌ End-to-end license plate recognition pipeline
        """)
    
    # Sidebar navigation
    st.sidebar.title("Navigation")
    page = st.sidebar.selectbox(
        "Choose a page",
        ["Dataset Management", "Model Training", "Inference", "Evaluation", "About"]
    )
    
    if page == "Dataset Management":
        dataset_management_page()
    elif page == "Model Training":
        model_training_page()
    elif page == "Inference":
        inference_page()
    elif page == "Evaluation":
        evaluation_page()
    else:
        about_page()

def dataset_management_page():
    st.header("📊 Dataset Management")
    
    # Dataset path configuration
    st.subheader("Dataset Configuration")
    dataset_path = st.text_input(
        "CCPD_Weather Dataset Path",
        value="./data/CCPD_Weather",
        help="Path to the CCPD_Weather dataset directory"
    )
    
    if st.button("Load Dataset Info"):
        if os.path.exists(dataset_path):
            try:
                loader = CCPDDataLoader(dataset_path)
                dataset_info = loader.get_dataset_info()
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Total Images", dataset_info.get('total_images', 0))
                with col2:
                    st.metric("Training Images", dataset_info.get('train_images', 0))
                with col3:
                    st.metric("Validation Images", dataset_info.get('val_images', 0))
                
                # Sample images
                st.subheader("Sample Images")
                sample_images = loader.get_sample_images(5)
                
                if sample_images:
                    cols = st.columns(len(sample_images))
                    for i, (img_path, annotation) in enumerate(sample_images):
                        with cols[i]:
                            try:
                                img = Image.open(img_path)
                                st.image(img, caption=f"Plate: {annotation.get('plate_text', 'N/A')}", use_column_width=True)
                            except Exception as e:
                                st.error(f"Error loading image: {str(e)}")
                
            except Exception as e:
                st.error(f"Error loading dataset: {str(e)}")
        else:
            st.error("Dataset path does not exist!")
    
    # Dataset preprocessing
    st.subheader("Dataset Preprocessing")
    col1, col2 = st.columns(2)
    
    with col1:
        img_size = st.number_input("Image Size", min_value=320, max_value=1024, value=640, step=32)
        augment = st.checkbox("Enable Data Augmentation", value=True)
    
    with col2:
        train_split = st.slider("Training Split", min_value=0.6, max_value=0.9, value=0.8, step=0.05)
        batch_size = st.selectbox("Batch Size", [8, 16, 32, 64], index=1)
    
    if st.button("Preprocess Dataset"):
        if os.path.exists(dataset_path):
            try:
                with st.spinner("Preprocessing dataset..."):
                    loader = CCPDDataLoader(dataset_path)
                    loader.preprocess_dataset(
                        img_size=img_size,
                        train_split=train_split,
                        augment=augment
                    )
                    st.success("Dataset preprocessed successfully!")
            except Exception as e:
                st.error(f"Error preprocessing dataset: {str(e)}")
        else:
            st.error("Please provide a valid dataset path!")

def model_training_page():
    st.header("🏋️ Model Training")
    
    if not ULTRALYTICS_AVAILABLE:
        st.error("⚠️ YOLOv8 training is not available on this platform. The ultralytics library is not compatible with ARM64 Linux.")
    
    tab1, tab2 = st.tabs(["YOLOv8 Detection", "CRNN OCR"])
    
    with tab1:
        st.subheader("YOLOv8 License Plate Detection Training")
        
        col1, col2 = st.columns(2)
        with col1:
            yolo_epochs = st.number_input("Epochs", min_value=1, max_value=500, value=100)
            yolo_batch = st.selectbox("Batch Size", [8, 16, 32], index=1, key="yolo_batch")
            yolo_lr = st.number_input("Learning Rate", min_value=0.0001, max_value=0.1, value=0.001, format="%.4f")
        
        with col2:
            yolo_img_size = st.number_input("Image Size", min_value=320, max_value=1024, value=640, step=32)
            yolo_patience = st.number_input("Early Stopping Patience", min_value=5, max_value=50, value=20)
            yolo_workers = st.number_input("Workers", min_value=1, max_value=8, value=4)
        
        if st.button("Start YOLOv8 Training", disabled=not ULTRALYTICS_AVAILABLE):
            try:
                config = Config()
                config.yolo_epochs = yolo_epochs
                config.yolo_batch_size = yolo_batch
                config.yolo_learning_rate = yolo_lr
                config.yolo_img_size = yolo_img_size
                config.yolo_patience = yolo_patience
                
                trainer = YOLOTrainer(config)
                
                # Create progress containers
                progress_bar = st.progress(0)
                status_text = st.empty()
                metrics_container = st.empty()
                
                with st.spinner("Training YOLOv8 model..."):
                    def progress_callback(epoch, total_epochs, metrics):
                        progress = epoch / total_epochs
                        progress_bar.progress(progress)
                        status_text.text(f"Epoch {epoch}/{total_epochs}")
                        
                        if metrics:
                            df = pd.DataFrame([metrics])
                            metrics_container.dataframe(df)
                    
                    trainer.train(progress_callback=progress_callback)
                    
                st.success("YOLOv8 training completed successfully!")
                
            except Exception as e:
                st.error(f"Error during YOLOv8 training: {str(e)}")
    
    with tab2:
        st.subheader("CRNN OCR Model Training")
        
        col1, col2 = st.columns(2)
        with col1:
            crnn_epochs = st.number_input("Epochs", min_value=1, max_value=500, value=200, key="crnn_epochs")
            crnn_batch = st.selectbox("Batch Size", [16, 32, 64, 128], index=1, key="crnn_batch")
            crnn_lr = st.number_input("Learning Rate", min_value=0.0001, max_value=0.1, value=0.0005, format="%.4f", key="crnn_lr")
        
        with col2:
            crnn_img_height = st.number_input("Image Height", min_value=32, max_value=128, value=64)
            crnn_img_width = st.number_input("Image Width", min_value=128, max_value=512, value=256)
            crnn_hidden_size = st.number_input("Hidden Size", min_value=128, max_value=512, value=256)
        
        if st.button("Start CRNN Training"):
            try:
                config = Config()
                config.crnn_epochs = crnn_epochs
                config.crnn_batch_size = crnn_batch
                config.crnn_learning_rate = crnn_lr
                config.crnn_img_height = crnn_img_height
                config.crnn_img_width = crnn_img_width
                config.crnn_hidden_size = crnn_hidden_size
                
                trainer = CRNNTrainer(config)
                
                # Create progress containers
                progress_bar = st.progress(0)
                status_text = st.empty()
                metrics_container = st.empty()
                
                with st.spinner("Training CRNN model..."):
                    def progress_callback(epoch, total_epochs, metrics):
                        progress = epoch / total_epochs
                        progress_bar.progress(progress)
                        status_text.text(f"Epoch {epoch}/{total_epochs}")
                        
                        if metrics:
                            df = pd.DataFrame([metrics])
                            metrics_container.dataframe(df)
                    
                    trainer.train(progress_callback=progress_callback)
                    
                st.success("CRNN training completed successfully!")
                
            except Exception as e:
                st.error(f"Error during CRNN training: {str(e)}")

def inference_page():
    st.header("🔍 License Plate Recognition Inference")
    
    # Initialize pipeline if not already done
    if st.session_state.pipeline is None:
        st.session_state.pipeline = initialize_pipeline()
    
    if st.session_state.pipeline is None:
        st.error("Failed to initialize pipeline. Please check your configuration.")
        return
    
    # Image upload
    st.subheader("Upload Image for Recognition")
    uploaded_file = st.file_uploader(
        "Choose an image...",
        type=['png', 'jpg', 'jpeg'],
        help="Upload an image containing license plates"
    )
    
    if uploaded_file is not None:
        # Display uploaded image
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded Image", use_column_width=True)
        
        # Inference parameters
        st.subheader("Inference Parameters")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            detection_conf = st.slider("Detection Confidence", 0.1, 1.0, 0.5, 0.1)
        with col2:
            iou_threshold = st.slider("IoU Threshold", 0.1, 1.0, 0.45, 0.05)
        with col3:
            max_detections = st.number_input("Max Detections", 1, 20, 10)
        
        if st.button("Recognize License Plates"):
            if not st.session_state.models_loaded:
                st.warning("Models not loaded. Please train models first or check model paths.")
                return
            
            try:
                with st.spinner("Processing image..."):
                    # Convert PIL image to numpy array
                    img_array = np.array(image)
                    
                    # Run inference
                    results = st.session_state.pipeline.predict(
                        img_array,
                        detection_conf=detection_conf,
                        iou_threshold=iou_threshold,
                        max_detections=max_detections
                    )
                    
                    if results['detections']:
                        st.success(f"Found {len(results['detections'])} license plate(s)!")
                        
                        # Visualize results
                        visualizer = ResultVisualizer()
                        annotated_img = visualizer.draw_results(img_array, results)
                        
                        st.image(annotated_img, caption="Detection Results", use_column_width=True)
                        
                        # Display detailed results
                        st.subheader("Recognition Results")
                        for i, detection in enumerate(results['detections']):
                            with st.expander(f"License Plate {i+1}"):
                                col1, col2 = st.columns(2)
                                with col1:
                                    st.write(f"**Text:** {detection['text']}")
                                    st.write(f"**Detection Confidence:** {detection['detection_conf']:.3f}")
                                    st.write(f"**OCR Confidence:** {detection['ocr_conf']:.3f}")
                                with col2:
                                    bbox = detection['bbox']
                                    st.write(f"**Bounding Box:**")
                                    st.write(f"x1: {bbox[0]}, y1: {bbox[1]}")
                                    st.write(f"x2: {bbox[2]}, y2: {bbox[3]}")
                                
                                # Show cropped license plate
                                cropped_plate = detection['cropped_image']
                                st.image(cropped_plate, caption="Cropped License Plate", width=200)
                    else:
                        st.info("No license plates detected in the image.")
                        
            except Exception as e:
                st.error(f"Error during inference: {str(e)}")
    
    # Batch processing
    st.subheader("Batch Processing")
    batch_folder = st.text_input("Folder path for batch processing", value="./test_images")
    
    if st.button("Process Batch"):
        if os.path.exists(batch_folder):
            try:
                with st.spinner("Processing batch..."):
                    image_files = [f for f in os.listdir(batch_folder) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
                    
                    if not image_files:
                        st.warning("No image files found in the specified folder.")
                        return
                    
                    results_summary = []
                    progress_bar = st.progress(0)
                    
                    for i, filename in enumerate(image_files):
                        img_path = os.path.join(batch_folder, filename)
                        img = cv2.imread(img_path)
                        
                        if img is not None:
                            results = st.session_state.pipeline.predict(img)
                            results_summary.append({
                                'filename': filename,
                                'plates_detected': len(results['detections']),
                                'recognized_texts': [det['text'] for det in results['detections']]
                            })
                        
                        progress_bar.progress((i + 1) / len(image_files))
                    
                    # Display batch results
                    st.subheader("Batch Processing Results")
                    df = pd.DataFrame(results_summary)
                    st.dataframe(df)
                    
                    # Download results as CSV
                    csv = df.to_csv(index=False)
                    st.download_button(
                        label="Download Results as CSV",
                        data=csv,
                        file_name="batch_recognition_results.csv",
                        mime="text/csv"
                    )
                    
            except Exception as e:
                st.error(f"Error during batch processing: {str(e)}")
        else:
            st.error("Batch folder does not exist!")

def evaluation_page():
    st.header("📈 Model Evaluation")
    
    # Load evaluation results if available
    config = Config()
    evaluator = ModelEvaluator(config)
    
    tab1, tab2 = st.tabs(["Detection Metrics", "OCR Metrics"])
    
    with tab1:
        st.subheader("YOLOv8 Detection Performance")
        
        if st.button("Evaluate Detection Model"):
            try:
                with st.spinner("Evaluating detection model..."):
                    detection_metrics = evaluator.evaluate_detection_model()
                    
                    if detection_metrics:
                        col1, col2, col3, col4 = st.columns(4)
                        with col1:
                            st.metric("mAP@0.5", f"{detection_metrics.get('map_50', 0):.3f}")
                        with col2:
                            st.metric("mAP@0.5:0.95", f"{detection_metrics.get('map_50_95', 0):.3f}")
                        with col3:
                            st.metric("Precision", f"{detection_metrics.get('precision', 0):.3f}")
                        with col4:
                            st.metric("Recall", f"{detection_metrics.get('recall', 0):.3f}")
                        
                        # Plot precision-recall curve if available
                        if 'pr_curve_data' in detection_metrics:
                            st.subheader("Precision-Recall Curve")
                            fig, ax = plt.subplots()
                            pr_data = detection_metrics['pr_curve_data']
                            ax.plot(pr_data['recall'], pr_data['precision'])
                            ax.set_xlabel('Recall')
                            ax.set_ylabel('Precision')
                            ax.set_title('Precision-Recall Curve')
                            st.pyplot(fig)
                    else:
                        st.warning("No detection metrics available. Please train the model first.")
                        
            except Exception as e:
                st.error(f"Error evaluating detection model: {str(e)}")
    
    with tab2:
        st.subheader("CRNN OCR Performance")
        
        if st.button("Evaluate OCR Model"):
            try:
                with st.spinner("Evaluating OCR model..."):
                    ocr_metrics = evaluator.evaluate_ocr_model()
                    
                    if ocr_metrics:
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.metric("Character Accuracy", f"{ocr_metrics.get('char_accuracy', 0):.3f}")
                        with col2:
                            st.metric("Word Accuracy", f"{ocr_metrics.get('word_accuracy', 0):.3f}")
                        with col3:
                            st.metric("Edit Distance", f"{ocr_metrics.get('edit_distance', 0):.3f}")
                        
                        # Confusion matrix for character recognition
                        if 'confusion_matrix' in ocr_metrics:
                            st.subheader("Character Confusion Matrix")
                            cm = ocr_metrics['confusion_matrix']
                            fig, ax = plt.subplots(figsize=(10, 8))
                            im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
                            ax.figure.colorbar(im, ax=ax)
                            st.pyplot(fig)
                    else:
                        st.warning("No OCR metrics available. Please train the model first.")
                        
            except Exception as e:
                st.error(f"Error evaluating OCR model: {str(e)}")
    
    # Model comparison
    st.subheader("Model Comparison")
    if st.button("Compare Model Versions"):
        try:
            comparison_data = evaluator.compare_model_versions()
            if comparison_data:
                st.dataframe(comparison_data)
            else:
                st.info("No multiple model versions found for comparison.")
        except Exception as e:
            st.error(f"Error comparing models: {str(e)}")

def about_page():
    st.header("ℹ️ About This System")
    
    st.markdown("""
    ## License Plate Recognition System
    
    This is a comprehensive end-to-end Automatic License Plate Recognition (ALPR) system built using state-of-the-art deep learning models.
    
    ### System Architecture
    
    **🔍 Detection Stage (YOLOv8):**
    - Detects license plates in images with high accuracy
    - Uses YOLOv8 object detection model
    - Configurable confidence thresholds and IoU parameters
    
    **📝 Recognition Stage (CRNN):**
    - Recognizes alphanumeric text from detected license plates
    - Convolutional Recurrent Neural Network with attention mechanism
    - Handles various font styles and lighting conditions
    
    ### Dataset
    **CCPD_Weather Dataset:**
    - Chinese City Parking Dataset with weather variations
    - Contains license plates under different weather conditions
    - Includes rain, snow, fog, and clear weather scenarios
    
    ### Features
    - ✅ Complete training pipeline for both models
    - ✅ Real-time inference with confidence scoring
    - ✅ Batch processing capabilities
    - ✅ Comprehensive evaluation metrics
    - ✅ Interactive web interface
    - ✅ Visualization of detection results
    
    ### Technical Stack
    - **Frontend:** Streamlit
    - **Detection:** Ultralytics YOLOv8
    - **OCR:** PyTorch CRNN
    - **Image Processing:** OpenCV, PIL
    - **Visualization:** Matplotlib
    - **Data Handling:** NumPy, Pandas
    
    ### Usage Workflow
    1. **Dataset Management:** Load and preprocess CCPD_Weather dataset
    2. **Model Training:** Train YOLOv8 detection and CRNN OCR models
    3. **Inference:** Upload images for license plate recognition
    4. **Evaluation:** Analyze model performance with detailed metrics
    
    ### Performance Metrics
    - **Detection:** mAP@0.5, mAP@0.5:0.95, Precision, Recall
    - **OCR:** Character accuracy, Word accuracy, Edit distance
    
    ---
    Built with ❤️ for accurate and robust license plate recognition.
    """)

if __name__ == "__main__":
    main()
