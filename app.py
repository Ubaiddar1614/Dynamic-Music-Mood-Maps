import streamlit as st
import matplotlib.pyplot as plt
import os
import tempfile
import time
import joblib
from feature_extractor import extract_features

st.set_page_config(page_title="Dynamic Music Mood Maps", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;800&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    
    .stApp {
        background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 100%);
        color: #f8fafc;
    }
    
    [data-testid="stSidebar"] {
        background-color: rgba(15, 23, 42, 0.6);
        backdrop-filter: blur(10px);
        border-right: 1px solid rgba(255, 255, 255, 0.1);
    }
    
    .main-title {
        font-size: 3.5rem;
        font-weight: 800;
        background: -webkit-linear-gradient(45deg, #3b82f6, #8b5cf6, #ec4899);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    
    .sub-title {
        font-size: 1.2rem;
        font-weight: 300;
        color: #94a3b8;
        margin-bottom: 2rem;
    }
    
    .team-member {
        padding: 0.8rem 1rem;
        margin-bottom: 0.8rem;
        background: rgba(255, 255, 255, 0.05);
        border-radius: 8px;
        border-left: 4px solid #8b5cf6;
        transition: transform 0.2s, background 0.2s;
        font-weight: 600;
    }
    .team-member:hover {
        transform: translateX(5px);
        background: rgba(255, 255, 255, 0.1);
    }
    
    .stButton>button {
        background: linear-gradient(45deg, #8b5cf6, #ec4899);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.5rem 2rem;
        font-weight: 600;
        transition: all 0.3s ease;
        width: 100%;
        margin-top: 1rem;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 10px 20px -10px rgba(236, 72, 153, 0.5);
    }
    
    .glass-container {
        background: rgba(255, 255, 255, 0.03);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 16px;
        padding: 2rem;
        box-shadow: 0 4px 30px rgba(0, 0, 0, 0.1);
        height: 100%;
    }
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-title">Dynamic Music Mood Maps</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Real-time emotional trajectory analysis on Russell\'s Circumplex Model</div>', unsafe_allow_html=True)

with st.sidebar:
    st.markdown("### 🧠 Project Team")
    st.markdown('<div class="team-member">Ubaid</div>', unsafe_allow_html=True)
    st.markdown('<div class="team-member">Subhan</div>', unsafe_allow_html=True)
    st.markdown('<div class="team-member">Burhan</div>', unsafe_allow_html=True)
    st.markdown('<div class="team-member">Zrtasha</div>', unsafe_allow_html=True)

col1, col2 = st.columns([1, 2], gap="large")

with col1:
    st.markdown('<div class="glass-container">', unsafe_allow_html=True)
    uploaded_file = st.file_uploader("Drop your audio track here", type=["mp3", "wav"])
    generate_btn = st.button("Generate Mood Map") if uploaded_file else False
    st.markdown('</div>', unsafe_allow_html=True)

if uploaded_file and generate_btn:
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded_file.name)[1]) as tmp_file:
            tmp_file.write(uploaded_file.read())
            tmp_path = tmp_file.name
            
        with st.spinner("Analyzing acoustics..."):
            features_df = extract_features(tmp_path)
            
        os.remove(tmp_path)
        
        if features_df is None or features_df.empty:
            st.error("Analysis failed. Please check the audio file.")
        else:
            model_path = "model_pipeline.joblib"
            if not os.path.exists(model_path):
                st.error("Model missing. Train the pipeline first.")
            else:
                pipeline = joblib.load(model_path)
                
                cols_to_drop = ['Frame_Index', 'Start_Time_s', 'End_Time_s', 'time_key']
                feature_cols = [c for c in features_df.columns if c not in cols_to_drop]
                
                predictions = pipeline.predict(features_df[feature_cols])
                valences, arousals = predictions[:, 0], predictions[:, 1]
                
                with col2:
                    st.markdown('<div class="glass-container">', unsafe_allow_html=True)
                    plot_placeholder = st.empty()
                    st.markdown('</div>', unsafe_allow_html=True)
                    
                history_v, history_a = [], []
                plt.style.use('dark_background')
                
                for i in range(len(predictions)):
                    history_v.append(valences[i])
                    history_a.append(arousals[i])
                    
                    fig, ax = plt.subplots(figsize=(7, 7))
                    fig.patch.set_facecolor('#0f172a')
                    ax.set_facecolor('#0f172a')
                    
                    ax.set_xlim(-1.1, 1.1)
                    ax.set_ylim(-1.1, 1.1)
                    
                    ax.axhline(0, color='white', alpha=0.2, lw=1, linestyle='--')
                    ax.axvline(0, color='white', alpha=0.2, lw=1, linestyle='--')
                    ax.set_xlabel("Valence (Negative ⟷ Positive)", color='#94a3b8', fontsize=10)
                    ax.set_ylabel("Arousal (Calm ⟷ Excited)", color='#94a3b8', fontsize=10)
                    
                    ax.spines['bottom'].set_color('#334155')
                    ax.spines['top'].set_color('#334155')
                    ax.spines['left'].set_color('#334155')
                    ax.spines['right'].set_color('#334155')
                    ax.tick_params(colors='#94a3b8')
                    
                    ax.text(0.5, 0.5, "Happy / Excited", color='#8b5cf6', alpha=0.3, fontsize=14, ha='center', va='center', weight='bold')
                    ax.text(-0.5, 0.5, "Angry / Tense", color='#ef4444', alpha=0.3, fontsize=14, ha='center', va='center', weight='bold')
                    ax.text(-0.5, -0.5, "Sad / Depressed", color='#3b82f6', alpha=0.3, fontsize=14, ha='center', va='center', weight='bold')
                    ax.text(0.5, -0.5, "Calm / Relaxed", color='#10b981', alpha=0.3, fontsize=14, ha='center', va='center', weight='bold')
                    
                    # Fading trail
                    if len(history_v) > 1:
                        ax.plot(history_v[:-1], history_a[:-1], color='#3b82f6', alpha=0.4, linestyle='-', marker='.', markersize=4, zorder=1)
                    
                    ax.plot(valences[i], arousals[i], color='#ec4899', marker='o', markersize=12, markeredgecolor='white', markeredgewidth=2, zorder=2)
                    
                    current_time = features_df.iloc[i]['Start_Time_s']
                    ax.text(-1.0, 1.0, f"{current_time:.1f}s", color='white', fontsize=12, weight='bold', verticalalignment='top', bbox=dict(facecolor='#1e293b', alpha=0.8, edgecolor='#334155', boxstyle='round,pad=0.5'))
                    
                    plot_placeholder.pyplot(fig)
                    plt.close(fig)
                    time.sleep(0.5)

    except Exception as e:
        st.error(f"Error: {e}")
