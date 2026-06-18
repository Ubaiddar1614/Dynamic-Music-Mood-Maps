import librosa
import pandas as pd
import numpy as np
import warnings
import os

def extract_features(file_path):
    if not os.path.exists(file_path):
        return None

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            y, sr = librosa.load(file_path, sr=None)
            
        if y is None or len(y) == 0:
            return None

        frame_length_sec = 0.5
        frame_length = int(frame_length_sec * sr)
        
        if len(y) < frame_length:
            frame_length = len(y)
            
        frames = librosa.util.frame(y, frame_length=frame_length, hop_length=frame_length)
        features_list = []
        
        for i in range(frames.shape[1]):
            frame = frames[:, i]
            if len(frame) == 0:
                continue
            
            mfccs = librosa.feature.mfcc(y=frame, sr=sr, n_mfcc=13)
            mfcc_means = np.mean(mfccs, axis=1)
            
            centroids = librosa.feature.spectral_centroid(y=frame, sr=sr)
            centroid_mean = np.mean(centroids)
            
            rms = librosa.feature.rms(y=frame)
            rms_mean = np.mean(rms)
            
            onset_env = librosa.onset.onset_strength(y=frame, sr=sr)
            tempo, _ = librosa.beat.beat_track(onset_envelope=onset_env, sr=sr)
            tempo_val = tempo[0] if isinstance(tempo, np.ndarray) else tempo
                
            frame_features = {
                'Frame_Index': i,
                'Start_Time_s': i * frame_length_sec,
                'End_Time_s': (i + 1) * frame_length_sec,
                'Spectral_Centroid_Mean': centroid_mean,
                'RMS_Energy_Mean': rms_mean,
                'Tempo_BPM': tempo_val
            }
            
            for j in range(13):
                frame_features[f'MFCC_{j+1}_Mean'] = mfcc_means[j]
                
            features_list.append(frame_features)
            
        return pd.DataFrame(features_list)

    except Exception:
        return None
