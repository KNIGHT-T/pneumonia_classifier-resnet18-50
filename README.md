# Pneumonia X-ray Image Classification (ResNet-18 & ResNet-50)

This project provides a deep learning solution for classifying chest X-ray images as either "Normal" or "Pneumonia" using ResNet-18 and ResNet-50 models. It includes model training, evaluation, and a simple web app for inference.

## Features
- Data preprocessing and augmentation for chest X-ray datasets
- Training and evaluation scripts for ResNet-18 and ResNet-50
- Pretrained model weights for best-performing models
- Interactive web app (Gradio) for image classification demo

## Directory Structure
```
├── check_app/            # Web app source code
├── chest_xray/           # Dataset (train/val/test folders)
├── Trained_model-res18/  # Saved ResNet-18 models
├── Trained_model-res50/  # Saved ResNet-50 models
├── pneumonia_classifier-resnet18.ipynb  # ResNet-18 training notebook
├── pneumonia_classifier-resnet50.ipynb  # ResNet-50 training notebook
├── pneumonia_classifier.py  # early test script
├── requirements.txt      # Python dependencies
├── environment.yaml      # Conda environment (optional)
└── README.md             # Project documentation
```

## Quick Start


1. **(Optional) Create a conda environment**
   ```sh
   conda env create -f environment.yaml
   conda activate pneumonia-env
   ```
   **(Optional) Create and activate a virtual environment**
   ```sh
   python3 -m venv venv
   source venv/bin/activate
   ```

2. **Install dependencies**
   ```sh
   conda env crate -f environment.yaml
   conda activate pneumonia-env
   ```

3. **Run the web app**
   ```sh
   cd check_app/
   python app.py
   ```
   **Note:** 
   - You may need to install `gradio` and `tensorflow` using `pip` if you haven't done so already in the previous step.
   - The app will be available at `http://localhost:7860`.
   - The pneumiona-classier notebook will automatically download the dataset and train the model if it doesn't exist. Please select the created conda environment to runing it.

## Model
- The notebook `pneumonia_classifier-resnet18.ipynb` and `pneumonia_classifier-resnet50.ipynb` will automatically save the tarined model to the `Trained_model_res18`and `Trained_model_res50` directory. Due to space use, it's been deleted.
- The best model weights are stored in `Trained_model_best_model`, it have two best verson of resnet18 and resnet50.
- By default, the app loads the best one as the ResNet-18 model. You can modify the app to use ResNet-50 if needed.

## Dataset
- The dataset should be placed in the `chest_xray/` directory with `train/`, `val/`, and `test/` subfolders.
- Each subfolder should contain class folders (e.g., `NORMAL`, `PNEUMONIA`).

## Notebooks
- `pneumonia_classifier.ipynb`: Training and evaluation for ResNet-18
- `pneumonia_classifier-resnet50.ipynb`: Training and evaluation for ResNet-50

## License
MIT License

## Disclaimer
This project is for research and educational purposes only. It is not intended for clinical use or medical diagnosis.
