# 🤖 Teachable Machine Clone - Hackathon MVP

A production-ready image classification tool built with Streamlit and TensorFlow. Train custom models in minutes using transfer learning!

## ✨ Features

### 1️⃣ Class Creator (Sidebar)
- **Add/Delete Classes**: Create unlimited classification categories
- **Image Upload**: Drag-drop 5-20 images per class
- **Format Validation**: Automatic checks for file size (max 5MB) and format (JPEG, PNG, BMP, GIF)
- **Real-time Status**: Visual indicators showing class readiness

### 2️⃣ One-Click Training
- **MobileNetV2 Transfer Learning**: Pre-trained ImageNet weights for fast convergence
- **Live Progress Animation**: `st.progress()` bar with epoch tracking
- **Real-time Metrics**: Training/validation accuracy display
- **Final Performance**: Accuracy metrics with delta indicators

### 3️⃣ Smart Predict
- **Drag-Drop Upload**: Instant prediction on new images
- **Predicted Class**: Large, color-coded result (green >70%, red <70%)
- **Confidence Bar**: Visual percentage indicator
- **Top-3 Chart**: Interactive Plotly bar chart with probabilities
- **Detailed Breakdown**: Expandable view with all class probabilities

## 🚀 Quick Start

### Local Setup
```bash
# Install dependencies
pip install -r requirements.txt

# Run the app
streamlit run app.py
```

### Replit Deployment
1. Upload all files to Replit
2. Click "Run" - auto-configured via `.replit`
3. App launches on port 8501

## 📋 Usage Guide

1. **Create Classes**: Add 2+ classes in the sidebar (e.g., "Cats", "Dogs")
2. **Upload Images**: Add 5-20 images per class using the file uploader
3. **Train Model**: Click "🚀 Train Model" when all classes are ready (green status)
4. **Predict**: Upload a test image to see classification results

## 🎨 Tech Stack

- **Frontend**: Streamlit (dark theme, responsive layout)
- **ML Framework**: TensorFlow 2.15 / Keras
- **Model**: MobileNetV2 (transfer learning, frozen base)
- **Visualization**: Plotly (interactive charts)
- **Image Processing**: Pillow (preprocessing to 224x224)

## 🛠️ Technical Details

### Architecture
- **Base Model**: MobileNetV2 (ImageNet weights, frozen)
- **Custom Layers**: GlobalAveragePooling2D → Dropout → Dense(128) → Dropout → Dense(num_classes)
- **Optimizer**: Adam (lr=0.001)
- **Loss**: Categorical Crossentropy

### Data Pipeline
- **Preprocessing**: RGB conversion, resize to 224x224, MobileNetV2-specific normalization
- **Validation Split**: 80/20 train/val split
- **Batch Size**: 16
- **Epochs**: 15 (configurable)

### State Management
- **Session State**: Stores classes, images, model, training history
- **Cache**: `@st.cache_resource` for model creation (prevents rebuilding)
- **No Database**: All data in-memory for demo speed

## ⚙️ Configuration

### Limits
- **Max File Size**: 5MB per image
- **Images per Class**: 5-20 (enforced)
- **Min Classes**: 2 for training
- **Supported Formats**: JPG, JPEG, PNG, BMP, GIF

### Customization
Edit `app.py` to modify:
- `epochs=15` (line ~205) - Training duration
- `batch_size=16` (line ~207) - Memory/speed trade-off
- `learning_rate=0.001` (line ~154) - Optimizer speed
- Target size `(224, 224)` (line ~74) - Input dimensions

## 🎯 Perfect For

- **Hackathons**: 3-hour build-to-demo timeline
- **Prototyping**: Quick ML validation without infrastructure
- **Education**: Teaching transfer learning concepts
- **MVPs**: Client demos with custom datasets

## 📊 Performance Tips

1. **Use Similar Images**: Consistent lighting/angles improve accuracy
2. **Balance Classes**: Equal images per class prevents bias
3. **Quality over Quantity**: 10 good images > 20 random ones
4. **Test Variety**: Predict on images different from training set

## 🔒 Limitations (By Design)

- ❌ No webcam (browser compatibility issues)
- ❌ No API endpoints (local inference only)
- ❌ No authentication (demo-focused)
- ❌ No persistent storage (session-based)
- ❌ No model export (use TensorFlow SavedModel if needed)

## 🐛 Troubleshooting

**Issue**: "Train Model" button disabled
- **Solution**: Ensure 2+ classes with 5-20 images each

**Issue**: Prediction confidence always low
- **Solution**: Add more diverse training images or retrain

**Issue**: Out of memory error
- **Solution**: Reduce batch size or number of images

## 📄 License

MIT License - Free for hackathons, demos, and learning!

## 🙌 Credits

Built for rapid prototyping using Google's MobileNetV2 architecture and Streamlit's reactive framework.

---

**Ready for your hackathon demo in 3 hours! 🚀**
