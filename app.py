import streamlit as st
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import img_to_array, load_img
from tensorflow.keras.utils import to_categorical
import numpy as np
from PIL import Image
import plotly.graph_objects as go
import io
import time

# Page Configuration
st.set_page_config(
    page_title="Teachable Machine Clone",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for dark theme
st.markdown("""
<style>
    .main {
        background-color: #0e1117;
    }
    .stButton>button {
        width: 100%;
        background-color: #1f77b4;
        color: white;
        border-radius: 8px;
        padding: 10px;
        font-weight: bold;
    }
    .stButton>button:hover {
        background-color: #145a8a;
    }
    .success-box {
        padding: 10px;
        background-color: #1e4620;
        border-left: 5px solid #28a745;
        border-radius: 5px;
        margin: 10px 0;
    }
    .error-box {
        padding: 10px;
        background-color: #4a1a1a;
        border-left: 5px solid #dc3545;
        border-radius: 5px;
        margin: 10px 0;
    }
    .class-card {
        background-color: #1e1e1e;
        padding: 15px;
        border-radius: 10px;
        margin: 10px 0;
        border: 1px solid #333;
    }
    h1, h2, h3 {
        color: #ffffff;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'classes' not in st.session_state:
    st.session_state.classes = {}
if 'model' not in st.session_state:
    st.session_state.model = None
if 'model_trained' not in st.session_state:
    st.session_state.model_trained = False
if 'class_names' not in st.session_state:
    st.session_state.class_names = []
if 'training_history' not in st.session_state:
    st.session_state.training_history = None

# Helper Functions
def validate_image(uploaded_file):
    """Validate uploaded image file"""
    if uploaded_file.size > 5 * 1024 * 1024:  # 5MB limit
        return False, "File size exceeds 5MB"
    
    try:
        img = Image.open(uploaded_file)
        if img.format.lower() not in ['jpeg', 'jpg', 'png', 'bmp', 'gif']:
            return False, "Invalid format. Use JPEG, PNG, BMP, or GIF"
        return True, "Valid"
    except Exception as e:
        return False, f"Error opening image: {str(e)}"

def preprocess_image(img, target_size=(224, 224)):
    """Preprocess image for MobileNetV2"""
    if isinstance(img, np.ndarray):
        img = Image.fromarray(img.astype('uint8'))
    img = img.convert('RGB')
    img = img.resize(target_size)
    img_array = img_to_array(img)
    img_array = tf.keras.applications.mobilenet_v2.preprocess_input(img_array)
    return img_array

def prepare_dataset():
    """Prepare dataset from session state classes"""
    X, y = [], []
    class_names = sorted(st.session_state.classes.keys())
    
    for class_idx, class_name in enumerate(class_names):
        for img_data in st.session_state.classes[class_name]:
            try:
                img = Image.open(io.BytesIO(img_data))
                processed_img = preprocess_image(img)
                X.append(processed_img)
                y.append(class_idx)
            except Exception as e:
                print(f"Skipping corrupted image in class {class_name}: {e}")
                continue
    
    X = np.array(X)
    y = to_categorical(y, num_classes=len(class_names))
    return X, y, class_names

@st.cache_resource
def create_model(num_classes):
    """Create MobileNetV2 transfer learning model"""
    base_model = MobileNetV2(
        input_shape=(224, 224, 3),
        include_top=False,
        weights='imagenet'
    )
    
    # Freeze base model
    base_model.trainable = False
    
    # Add custom layers
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dropout(0.2)(x)
    x = Dense(128, activation='relu')(x)
    x = Dropout(0.2)(x)
    predictions = Dense(num_classes, activation='softmax')(x)
    
    model = Model(inputs=base_model.input, outputs=predictions)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model

def train_model(X, y, epochs=10):
    """Train the model with progress tracking"""
    num_classes = y.shape[1]
    model = create_model(num_classes)
    
    progress_bar = st.progress(0)
    status_text = st.empty()
    metrics_placeholder = st.empty()
    
    class CustomCallback(tf.keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            progress = (epoch + 1) / epochs
            progress_bar.progress(progress)
            status_text.text(f"Epoch {epoch + 1}/{epochs}")
            
            col1, col2 = metrics_placeholder.columns(2)
            col1.metric("Training Accuracy", f"{logs['accuracy']:.2%}")
            col2.metric("Training Loss", f"{logs['loss']:.4f}")
    
    history = model.fit(
        X, y,
        epochs=epochs,
        batch_size=16,
        validation_split=0.2,
        callbacks=[CustomCallback()],
        verbose=0
    )
    
    progress_bar.empty()
    status_text.empty()
    
    return model, history

def predict_image(model, img, class_names):
    """Predict class for a single image"""
    processed_img = preprocess_image(img)
    processed_img = np.expand_dims(processed_img, axis=0)
    predictions = model.predict(processed_img, verbose=0)[0]
    
    # Get top 3 predictions
    top_3_idx = np.argsort(predictions)[-3:][::-1]
    top_3_classes = [class_names[i] for i in top_3_idx]
    top_3_probs = [float(predictions[i]) for i in top_3_idx]
    
    return top_3_classes, top_3_probs

# Sidebar - Class Creator
st.sidebar.title("🎨 Class Creator")
st.sidebar.markdown("---")

# Add new class
with st.sidebar.expander("➕ Add New Class", expanded=True):
    new_class_name = st.text_input("Class Name", key="new_class_input")
    if st.button("Create Class"):
        if new_class_name and new_class_name not in st.session_state.classes:
            st.session_state.classes[new_class_name] = []
            st.session_state.model_trained = False
            st.success(f"✓ Class '{new_class_name}' created!")
            st.rerun()
        elif new_class_name in st.session_state.classes:
            st.error("Class already exists!")
        else:
            st.error("Please enter a class name")

# Display existing classes
st.sidebar.markdown("### 📁 Existing Classes")
if st.session_state.classes:
    for class_name in sorted(st.session_state.classes.keys()):
        with st.sidebar.expander(f"🏷️ {class_name} ({len(st.session_state.classes[class_name])} images)"):
            # Upload images
            uploaded_files = st.file_uploader(
                f"Upload images for {class_name}",
                type=['jpg', 'jpeg', 'png', 'bmp', 'gif'],
                accept_multiple_files=True,
                key=f"upload_{class_name}"
            )
            
            if uploaded_files:
                valid_count = 0
                for uploaded_file in uploaded_files:
                    is_valid, message = validate_image(uploaded_file)
                    if is_valid:
                        uploaded_file.seek(0)
                        img_bytes = uploaded_file.read()
                        if img_bytes not in st.session_state.classes[class_name]:
                            st.session_state.classes[class_name].append(img_bytes)
                            valid_count += 1
                            st.session_state.model_trained = False
                
                if valid_count > 0:
                    st.success(f"✓ Added {valid_count} image(s)")
                    st.rerun()
            
            # Show image count status
            img_count = len(st.session_state.classes[class_name])
            if img_count < 5:
                st.warning(f"⚠️ Need {5 - img_count} more images (min: 5)")
            elif img_count > 20:
                st.info(f"ℹ️ Maximum 20 images per class")
            else:
                st.success(f"✓ {img_count} images ready")
            
            # Delete class button
            if st.button(f"🗑️ Delete {class_name}", key=f"delete_{class_name}"):
                del st.session_state.classes[class_name]
                st.session_state.model_trained = False
                st.rerun()
else:
    st.sidebar.info("No classes yet. Create one to get started!")

# Main Content
st.title("🤖 Teachable Machine Clone")
st.markdown("### Train a custom image classifier in minutes")

# Training Section
st.markdown("---")
st.header("⚡ One-Click Training")

col1, col2, col3 = st.columns(3)
total_classes = len(st.session_state.classes)
total_images = sum(len(images) for images in st.session_state.classes.values())
ready_classes = sum(1 for images in st.session_state.classes.values() if 5 <= len(images) <= 20)

col1.metric("Total Classes", total_classes)
col2.metric("Total Images", total_images)
col3.metric("Ready Classes", ready_classes, delta=f"{ready_classes}/{total_classes}")

# Training button
if total_classes >= 2 and ready_classes == total_classes:
    if st.button("🚀 Train Model", type="primary", use_container_width=True):
        with st.spinner("Preparing dataset..."):
            X, y, class_names = prepare_dataset()
            st.session_state.class_names = class_names
        
        st.info(f"Training on {len(X)} images across {len(class_names)} classes...")
        
        try:
            model, history = train_model(X, y, epochs=15)
            st.session_state.model = model
            st.session_state.model_trained = True
            st.session_state.training_history = history
            
            # Display final metrics
            final_acc = history.history['accuracy'][-1]
            final_val_acc = history.history['val_accuracy'][-1]
            
            col1, col2 = st.columns(2)
            col1.metric("Final Training Accuracy", f"{final_acc:.2%}", 
                       delta=f"{final_acc - history.history['accuracy'][0]:.2%}")
            col2.metric("Final Validation Accuracy", f"{final_val_acc:.2%}",
                       delta_color="normal" if final_val_acc > 0.7 else "inverse")
            
            st.markdown('<div class="success-box">✓ Model trained successfully!</div>', 
                       unsafe_allow_html=True)
            
        except Exception as e:
            st.markdown(f'<div class="error-box">✗ Training failed: {str(e)}</div>', 
                       unsafe_allow_html=True)
else:
    if total_classes < 2:
        st.warning("⚠️ Create at least 2 classes to train")
    else:
        st.warning(f"⚠️ Ensure all classes have 5-20 images ({ready_classes}/{total_classes} ready)")

# Prediction Section
st.markdown("---")
st.header("🔮 Smart Predict")

if st.session_state.model_trained and st.session_state.model:
    uploaded_predict = st.file_uploader(
        "Drag & drop an image to classify",
        type=['jpg', 'jpeg', 'png', 'bmp', 'gif'],
        key="predict_upload"
    )
    
    if uploaded_predict:
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.subheader("📸 Input Image")
            img = Image.open(uploaded_predict)
            st.image(img, use_container_width=True)
        
        with col2:
            st.subheader("📊 Predictions")
            
            # Get predictions
            top_3_classes, top_3_probs = predict_image(
                st.session_state.model, 
                img, 
                st.session_state.class_names
            )
            
            # Display predicted class
            predicted_class = top_3_classes[0]
            confidence = top_3_probs[0]
            
            # Confidence indicator
            if confidence >= 0.7:
                st.markdown(f'<div class="success-box"><h2>✓ {predicted_class}</h2></div>', 
                           unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="error-box"><h2>⚠ {predicted_class}</h2></div>', 
                           unsafe_allow_html=True)
            
            # Confidence bar
            st.metric("Confidence", f"{confidence:.1%}")
            st.progress(confidence)
            
            # Top 3 probabilities chart
            st.markdown("#### Top 3 Predictions")
            
            fig = go.Figure(data=[
                go.Bar(
                    y=top_3_classes,
                    x=top_3_probs,
                    orientation='h',
                    marker=dict(
                        color=['#28a745' if i == 0 else '#1f77b4' for i in range(3)],
                        line=dict(color='#fff', width=1)
                    ),
                    text=[f'{p:.1%}' for p in top_3_probs],
                    textposition='auto',
                )
            ])
            
            fig.update_layout(
                template='plotly_dark',
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                xaxis=dict(title='Probability', range=[0, 1]),
                yaxis=dict(title='Class'),
                height=250,
                margin=dict(l=0, r=0, t=0, b=0)
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            # Detailed probabilities
            with st.expander("📋 Detailed Probabilities"):
                for cls, prob in zip(top_3_classes, top_3_probs):
                    st.write(f"**{cls}**: {prob:.2%}")
else:
    st.info("👆 Train a model first to start predicting!")

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666; padding: 20px;'>
    <p>Built with Streamlit + TensorFlow | MobileNetV2 Transfer Learning</p>
    <p>Perfect for 3-hour hackathon demos 🚀</p>
</div>
""", unsafe_allow_html=True)
