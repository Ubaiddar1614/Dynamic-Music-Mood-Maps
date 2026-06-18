# 🎵 Dynamic Music Mood Maps

Welcome to the **Dynamic Music Mood Maps** project! This repository contains a machine learning pipeline and an interactive web application that predicts and visualizes the real-time emotional trajectory of any audio track on Russell's Circumplex Model (Valence & Arousal).


---

## 🌟 Features
* **Acoustic Feature Extraction:** Uses `librosa` to break audio tracks into 500ms rolling windows and extracts critical features (MFCCs, Spectral Centroid, RMS Energy, Tempo).
* **Machine Learning Pipeline:** A robust `scikit-learn` pipeline (`StandardScaler` -> `MultiOutputRegressor(SVR)`) trained on the DEAM dataset to predict continuous Valence and Arousal variables.
* **Premium Web UI:** A beautiful, dark-themed Streamlit application with glassmorphism effects.
* **Real-Time Animation:** Generates a dynamic, animated plotting trail showing exactly how a song's mood shifts second-by-second.

---

## 📂 Project Structure
* `app.py` - The main Streamlit web application.
* `feature_extractor.py` - The core logic for slicing audio and extracting MFCCs/Tempo/etc.
* `model_pipeline.py` - The architecture for our Support Vector Regression pipeline.
* `train_real_model.py` - The script that aligns DEAM CSV annotations with extracted audio features to train the model.
* `model_pipeline.joblib` - The saved, pre-trained model artifact.

---

## ⚙️ Installation & Setup

If you are cloning this repository, follow these steps to get the app running on your local machine:

### 1. Prerequisites
Ensure you have **Python 3.8+** installed on your system.

### 2. Create a Virtual Environment
It is highly recommended to isolate the project dependencies using a virtual environment:
```bash
# On Windows
python -m venv venv
venv\Scripts\activate

# On Mac/Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
Install the required machine learning and web frameworks:
```bash
pip install streamlit pandas numpy scikit-learn librosa matplotlib tqdm
```

### 4. Run the Web App
If you already have the pre-trained `model_pipeline.joblib` file in your directory, simply launch the app:
```bash
streamlit run app.py
```

---

## 🏋️‍♂️ Training the Model (Optional)
If you want to re-train the pipeline from scratch using the DEAM dataset, ensure your folder structure looks like this:
```text
📦 project-root
 ┣ 📂 data
 ┃ ┣ 📂 audio
 ┃ ┃ ┗ 📂 MEMD_audio (place your .mp3/.wav files here)
 ┃ ┣ 📂 arousal (place your {song_id}.csv files here)
 ┃ ┗ 📂 valence (place your {song_id}.csv files here)
```
Then, execute the training script:
```bash
python train_real_model.py
```
This will automatically align timestamps, ignore `NaN` values, and overwrite the `model_pipeline.joblib` file with your new model.
