import os
import glob
import pandas as pd
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error
import joblib
from feature_extractor import extract_features

def process_deam_dataset():
    audio_dir = os.path.join("data", "audio", "MEMD_audio")
    arousal_dir = os.path.join("data", "arousal")
    valence_dir = os.path.join("data", "valence")
    
    audio_files = sorted(glob.glob(os.path.join(audio_dir, "*.mp3")) + glob.glob(os.path.join(audio_dir, "*.wav")))
    
    X_list, y_list = [], []
    
    for audio_path in tqdm(audio_files[:50], desc="Processing DEAM Audio"):
        song_id = os.path.splitext(os.path.basename(audio_path))[0]
        arousal_path = os.path.join(arousal_dir, f"{song_id}.csv")
        valence_path = os.path.join(valence_dir, f"{song_id}.csv")
        
        if not os.path.exists(arousal_path) or not os.path.exists(valence_path):
            continue
            
        arousal_df = pd.read_csv(arousal_path).apply(pd.to_numeric, errors='coerce')
        valence_df = pd.read_csv(valence_path).apply(pd.to_numeric, errors='coerce')
        
        features_df = extract_features(audio_path)
        if features_df is None or features_df.empty:
            continue
            
        arousal_mean = arousal_df.mean(axis=0, skipna=True).to_frame(name='Arousal')
        valence_mean = valence_df.mean(axis=0, skipna=True).to_frame(name='Valence')
        targets_df = arousal_mean.join(valence_mean, how='inner')
        
        features_df['time_key'] = 'sample_' + (features_df['Start_Time_s'] * 1000).round().astype(int).astype(str) + 'ms'
        features_df.set_index('time_key', inplace=True)
        
        aligned_df = features_df.join(targets_df, how='inner').dropna(subset=['Arousal', 'Valence'])
        
        if aligned_df.empty:
            continue
            
        feature_cols = [c for c in aligned_df.columns if c not in ['Frame_Index', 'Start_Time_s', 'End_Time_s', 'Arousal', 'Valence', 'time_key']]
        X_list.append(aligned_df[feature_cols])
        y_list.append(aligned_df[['Valence', 'Arousal']])
        
    if not X_list:
        print("No valid aligned data found.")
        return
        
    X = pd.concat(X_list, ignore_index=True)
    y = pd.concat(y_list, ignore_index=True)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('regressor', MultiOutputRegressor(SVR(kernel='rbf', C=1.0, epsilon=0.1)))
    ])
    
    pipeline.fit(X_train, y_train)
    mse = mean_squared_error(y_test, pipeline.predict(X_test))
    
    print(f"Mean Squared Error (MSE) on test set: {mse:.4f}")
    joblib.dump(pipeline, "model_pipeline.joblib")

if __name__ == "__main__":
    process_deam_dataset()
