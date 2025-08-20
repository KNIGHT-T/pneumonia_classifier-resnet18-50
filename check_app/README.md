# Pneumonia X-ray Classification Demo

This project is a simple web application for classifying chest X-ray images as either "Normal" or "Pneumonia" using a ResNet-18 model trained with PyTorch. The app provides an interactive interface built with Gradio.

## Features
- Upload or drag-and-drop a chest X-ray image for prediction
- Returns the probability for both classes (Normal, Pneumonia)
- Easy-to-use web interface

## Requirements
- Python 3.8+
- See `requirements.txt` for all dependencies

## Quick Start

1. **If you follow the upeer layer Readme, you should have a virtual environment named `pneumonia-env` activated.**
   - If not, activate the virtual environment using the following command:
    
   ```
   conda activate pneumonia-env
   ```


2. **(Optional)For the case not want to use the upeer layer code, you can follow the steps below to Create and activate a virtual environment**
   
   for **macOS/Linux**:
   ```
   python3 -m venv .venv_mac
   source ./.venv_mac/bin/activate
   ```
   ```
   python3 -m venv appvenv
   ```
   for **Windows**:
   ```
   .\appvenv\Scripts\activate
   ```

3. **Install dependencies**
   ```sh
   pip install -r requirements.txt
   ```

4. **Run the app**
   ```sh
   python app.py
   ```
   The app will be available at `http://localhost:7860` by default.

## Model Weights
- The app loads the best ResNet-18 model weights by default: `resnet18_best_model_lr0.001_epoch11_20250811_212430.pth`
- Make sure this file is present in the app directory or update the path in `app.py` if needed.

## Notes
- This demo is for educational purposes only and should not be used for medical diagnosis.
- If you want to use your own model, modify the `load_model` function in `app.py` accordingly.

