import os
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Import custom modules
from src.speech_to_text import transcribe_audio, analyze_speech_metrics
from src.nlp_analysis import (
    INTERVIEW_QUESTIONS,
    calculate_relevance_and_keywords,
    check_grammar_and_spelling,
    generate_feedback_report
)
from src.ml_model import predict_score, train_model
from src.report_generator import generate_report_text

# Set page config
st.set_page_config(
    page_title="AI Interview Performance Analyzer",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Injection of custom premium CSS styling
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    /* Main container styling */
    .reportview-container {
        background: #0F172A;
    }
    
    /* Premium Headers */
    .main-header {
        font-size: 2.8rem;
        font-weight: 800;
        background: linear-gradient(135deg, #38BDF8, #818CF8);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    
    .subheader {
        font-size: 1.1rem;
        color: #94A3B8;
        margin-bottom: 2rem;
    }
    
    /* Card Styles */
    .metric-card {
        background: rgba(30, 41, 59, 0.7);
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 12px;
        padding: 1.5rem;
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    .metric-card:hover {
        transform: translateY(-2px);
        border-color: rgba(99, 102, 241, 0.4);
    }
    
    /* Dynamic Badges */
    .badge-strength {
        background-color: rgba(16, 185, 129, 0.15);
        color: #10B981;
        padding: 0.25rem 0.6rem;
        border-radius: 6px;
        font-size: 0.85rem;
        font-weight: 600;
        display: inline-block;
        margin-bottom: 0.5rem;
    }
    
    .badge-weakness {
        background-color: rgba(239, 68, 68, 0.15);
        color: #EF4444;
        padding: 0.25rem 0.6rem;
        border-radius: 6px;
        font-size: 0.85rem;
        font-weight: 600;
        display: inline-block;
        margin-bottom: 0.5rem;
    }
    
    .badge-neutral {
        background-color: rgba(245, 158, 11, 0.15);
        color: #F59E0B;
        padding: 0.25rem 0.6rem;
        border-radius: 6px;
        font-size: 0.85rem;
        font-weight: 600;
        display: inline-block;
        margin-bottom: 0.5rem;
    }
    
    /* Custom Streamlit adjustments */
    div[data-testid="stMetricValue"] {
        font-size: 2.2rem;
        font-weight: 700;
        color: #38BDF8;
    }
</style>
""", unsafe_allow_html=True)

# App Title & Subtitle
st.markdown("<h1 class='main-header'>AI Interview Performance Analyzer</h1>", unsafe_allow_html=True)
st.markdown("<p class='subheader'>Master your presentation. Analyze language patterns, grammar accuracy, relevance alignment, and vocal pacing instantly.</p>", unsafe_allow_html=True)

# ----------------- SIDEBAR -----------------
st.sidebar.image("https://img.icons8.com/clouds/200/000000/microphone.png", width=100)
st.sidebar.title("Configuration")

# Question Selector
question_list = list(INTERVIEW_QUESTIONS.keys())
selected_question = st.sidebar.selectbox("Choose Interview Question:", question_list)

# Display tips for selected question
st.sidebar.markdown("---")
st.sidebar.markdown("### 💡 Strategy & Tips")
st.sidebar.info(INTERVIEW_QUESTIONS[selected_question]["tips"])

# Setup model auto-train status
st.sidebar.markdown("---")
st.sidebar.markdown("### 🤖 ML Engine Status")
model_file_exists = os.path.exists(os.path.join('models', 'interview_model.pkl'))
if model_file_exists:
    st.sidebar.success("Random Forest Model: Loaded & Active")
else:
    st.sidebar.warning("Random Forest Model: Missing")
    if st.sidebar.button("Train Model Now"):
        with st.spinner("Training model on synthetic dataset..."):
            train_model()
            st.sidebar.success("Successfully trained & loaded!")
            st.rerun()

# ----------------- MAIN INTERFACE -----------------

# Interactive section for response method
input_method = st.radio("Select how you want to answer:", ["🎙️ Record Voice / Upload Audio", "✍️ Type Answer Text"], horizontal=True)

user_response_text = ""
is_voice_used = False
audio_file_path = "temp_recording.wav"

if input_method == "🎙️ Record Voice / Upload Audio":
    is_voice_used = True
    
    # Modern Audio Input Widget (Streamlit 1.34+)
    recorded_audio = st.audio_input("Record your answer directly:")
    
    st.markdown("##### OR")
    
    # File Uploader as fallback
    uploaded_file = st.file_uploader("Upload pre-recorded WAV file:", type=["wav"])
    
    selected_audio = None
    if recorded_audio is not None:
        selected_audio = recorded_audio
    elif uploaded_file is not None:
        selected_audio = uploaded_file
        
    if selected_audio is not None:
        # Save audio file to temp path
        with open(audio_file_path, "wb") as f:
            f.write(selected_audio.read())
            
        st.audio(audio_file_path, format="audio/wav")
        
        # Audio Transcription Step
        with st.spinner("Processing speech. Transcribing audio to text..."):
            transcription_result = transcribe_audio(audio_file_path)
            
        if transcription_result["success"]:
            st.success("Transcription complete!")
            # Display transcribed text and allow correction
            user_response_text = st.text_area(
                "Review and edit your transcribed answer below if needed:", 
                value=transcription_result["text"], 
                height=150
            )
        else:
            st.error(f"Speech Processing Error: {transcription_result['error']}")
            st.info("Please speak clearly and ensure your audio is in a standard WAV format, or try the 'Type Answer' tab.")
else:
    # Text entry mode
    user_response_text = st.text_area("Type your answer here:", placeholder="Enter your detailed answer here... (minimum 15 words suggested)", height=200)

# Check if we are ready to analyze
if user_response_text:
    word_count = len(user_response_text.split())
    
    st.markdown("---")
    if st.button("🚀 Analyze My Performance", use_container_width=True):
        if word_count < 5:
            st.warning("Please provide a longer response (at least 5 words) for analysis.")
        else:
            with st.spinner("Analyzing response. Running NLP parser and ML scoring models..."):
                # 1. NLP Relevance Analysis
                relevance_score, keyword_count, matched_keywords = calculate_relevance_and_keywords(user_response_text, selected_question)
                
                # 2. Spelling and Grammar Analysis
                grammar_score, spelling_errors, grammar_issues = check_grammar_and_spelling(user_response_text)
                
                # 3. Speech Metrics (if voice was used)
                speech_metrics = {
                    "duration_seconds": 0.0,
                    "word_count": word_count,
                    "wpm": 0,
                    "speed_category": "N/A",
                    "filler_counts": {},
                    "total_fillers": 0,
                    "filler_percentage": 0.0,
                    "is_voice": is_voice_used
                }
                
                if is_voice_used and os.path.exists(audio_file_path):
                    voice_analysis = analyze_speech_metrics(user_response_text, audio_file_path)
                    speech_metrics.update(voice_analysis)
                
                # 4. Machine Learning Scoring
                # Map grammar score (30-100) to standard communications score (0.0 to 1.0)
                # If speech is used, penalty for high filler word density or poor pacing is integrated
                base_comm_score = grammar_score / 100.0
                if is_voice_used and speech_metrics["word_count"] > 0:
                    # Penalize based on filler percentage (up to 20% penalty)
                    filler_penalty = min(speech_metrics["filler_percentage"] / 100.0 * 2.0, 0.2)
                    # Penalize based on pacing mismatch
                    pace_penalty = 0.0
                    if speech_metrics["speed_category"] != "Optimal":
                        pace_penalty = 0.1
                    comm_score = max(0.2, base_comm_score - filler_penalty - pace_penalty)
                else:
                    comm_score = base_comm_score
                    
                # Predict overall performance score using Random Forest
                predicted_overall = predict_score(
                    answer_length=word_count,
                    keyword_count=keyword_count,
                    relevance_score=relevance_score,
                    communication_score=comm_score
                )
                
                # Build complete metrics block
                full_metrics = {
                    "word_count": word_count,
                    "relevance_score": relevance_score,
                    "keyword_count": keyword_count,
                    "grammar_score": grammar_score,
                    "comm_score": comm_score,
                    **speech_metrics
                }
                
                # 5. Feedback generation
                feedback = generate_feedback_report(full_metrics, predicted_overall, selected_question)
                
                # Generate Report Text for download button
                report_content = generate_report_text(selected_question, user_response_text, full_metrics, feedback)

            # ----------------- DISPLAY ANALYSIS REPORT -----------------
            st.markdown("### 📊 Performance Analysis Report")
            
            # Layout columns: Score and Key stats
            col1, col2, col3 = st.columns([1, 1.2, 1.8])
            
            with col1:
                # Radial/Donut gauge or simple container for score
                st.markdown("<div class='metric-card' style='text-align: center;'>", unsafe_allow_html=True)
                st.markdown("<p style='font-size: 1rem; color: #94A3B8; margin-bottom: 0.2rem;'>OVERALL SCORE</p>", unsafe_allow_html=True)
                st.markdown(f"<h1 style='font-size: 4.5rem; margin: 0; color: #6366F1;'>{predicted_overall}%</h1>", unsafe_allow_html=True)
                
                # Visual gauge colors based on rating
                if predicted_overall >= 80:
                    st.markdown("<span class='badge-strength'>EXCELLENT</span>", unsafe_allow_html=True)
                elif predicted_overall >= 60:
                    st.markdown("<span class='badge-neutral'>GOOD</span>", unsafe_allow_html=True)
                else:
                    st.markdown("<span class='badge-weakness'>NEEDS WORK</span>", unsafe_allow_html=True)
                st.markdown("</div>", unsafe_allow_html=True)
                
            with col2:
                st.markdown("<div class='metric-card'>", unsafe_allow_html=True)
                st.markdown("##### 📈 Quick Statistics")
                st.write(f"⏱️ **Word Count:** {word_count} words")
                st.write(f"🔍 **Key Vocabularies:** {keyword_count} matched")
                st.write(f"🎯 **Relevance Level:** {int(relevance_score * 100)}%")
                st.write(f"📝 **Language Score:** {grammar_score}/100")
                st.markdown("</div>", unsafe_allow_html=True)
                
            with col3:
                # Plot dynamic charts of sub-metrics
                st.markdown("<div class='metric-card'>", unsafe_allow_html=True)
                st.markdown("##### 📊 Metric Breakdown")
                
                # Create structured progress bars
                st.write("Relevance Alignment")
                st.progress(float(relevance_score))
                
                st.write("Grammar & Structure")
                st.progress(float(grammar_score / 100.0))
                
                st.write("Vocabulary Richness (Keyword Coverage)")
                st.progress(float(min(keyword_count / 8.0, 1.0)))
                
                if is_voice_used:
                    st.write("Pacing Clarity (Speaking rate)")
                    # optimal wpm range ~110-150. Map WPM to 0.0-1.0 scale
                    wpm_pct = min(max(speech_metrics["wpm"] / 150.0, 0.0), 1.0)
                    st.progress(float(wpm_pct))
                st.markdown("</div>", unsafe_allow_html=True)

            st.write("")
            
            # Second Row: Qualitative Feedback & Details
            tab1, tab2, tab3 = st.tabs(["💡 Qualitative Feedback", "🗣️ Speech Analysis", "🔍 Grammar & Spelling Details"])
            
            with tab1:
                col_strengths, col_weakness = st.columns(2)
                
                with col_strengths:
                    st.markdown("#### 🌟 Key Strengths")
                    for s in feedback["strengths"]:
                        st.markdown(f"✅ {s}")
                        
                with col_weakness:
                    st.markdown("#### ⚠️ Focus Areas")
                    if feedback["weak_areas"]:
                        for w in feedback["weak_areas"]:
                            st.markdown(f"❌ {w}")
                    else:
                        st.write("Nice job! No major weak areas detected. You answered the question very professionally.")
                
                st.markdown("---")
                st.markdown("#### 💡 Next-Step Improvement Action Plan")
                for sug in feedback["suggestions"]:
                    st.markdown(f"👉 {sug}")
            
            with tab2:
                if is_voice_used:
                    col_sp1, col_sp2 = st.columns(2)
                    with col_sp1:
                        st.markdown("#### 🎙️ Speaking Pacing")
                        st.write(f"- **Words Per Minute (WPM):** `{speech_metrics['wpm']}`")
                        st.write(f"- **Pace Rating:** `{speech_metrics['speed_category']}` (Standard: 110-150 WPM)")
                        st.write(f"- **Speech Duration:** `{speech_metrics['duration_seconds']}` seconds")
                    with col_sp2:
                        st.markdown("#### 🛑 Vocal Fillers")
                        st.write(f"- **Total Fillers Caught:** `{speech_metrics['total_fillers']}` words")
                        st.write(f"- **Filler Rate:** `{speech_metrics['filler_percentage']}%` of total vocabulary")
                        if speech_metrics["filler_counts"]:
                            st.write("**Specific filler occurrences:**")
                            st.json(speech_metrics["filler_counts"])
                else:
                    st.info("Speaking pace and filler-word tracking are only available for voice/audio recording modes. Try the voice input to evaluate your verbal delivery.")
            
            with tab3:
                col_g1, col_g2 = st.columns(2)
                with col_g1:
                    st.markdown("#### 📝 Grammar Check Summary")
                    if grammar_issues:
                        for issue in grammar_issues:
                            st.markdown(f"- ⚠️ {issue}")
                    else:
                        st.success("Perfect sentence structures! No structural warnings or run-on sentences detected.")
                
                with col_g2:
                    st.markdown("#### ✏️ Spelling Correction Hints")
                    if spelling_errors:
                        # Convert to DataFrame
                        spell_df = pd.DataFrame(spelling_errors)
                        spell_df.columns = ["Your Input", "Suggested Word"]
                        st.table(spell_df)
                    else:
                        st.success("No spelling typos identified in your answer.")
            
            # Download Button for the complete report
            st.markdown("---")
            st.download_button(
                label="📥 Download Performance Report (Markdown)",
                data=report_content,
                file_name=f"interview_performance_report_{selected_question.lower().replace(' ', '_').replace('?', '')}.md",
                mime="text/markdown",
                use_container_width=True
            )
