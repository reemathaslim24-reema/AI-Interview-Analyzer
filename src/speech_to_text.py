import os
import re
import wave
import speech_recognition as sr

def get_wav_duration(audio_path):
    """
    Retrieves the duration of a WAV audio file in seconds.
    Uses Python's built-in wave library.
    """
    try:
        with wave.open(audio_path, 'rb') as wav_file:
            frames = wav_file.getnframes()
            rate = wav_file.getframerate()
            duration = frames / float(rate)
            return duration
    except Exception as e:
        print(f"Error reading WAV duration: {e}")
        return None

def transcribe_audio(audio_path):
    """
    Transcribes a WAV audio file to text using SpeechRecognition (Google Web Speech API).
    Returns a dictionary with status, text, and optional error message.
    """
    recognizer = sr.Recognizer()
    
    if not os.path.exists(audio_path):
        return {
            "success": False,
            "text": "",
            "error": f"Audio file not found: {audio_path}"
        }
        
    try:
        with sr.AudioFile(audio_path) as source:
            # Adjust for ambient noise
            recognizer.adjust_for_ambient_noise(source, duration=0.5)
            audio_data = recognizer.record(source)
            
        # Transcribe using Google Web Speech API (free, internet connection required)
        text = recognizer.recognize_google(audio_data)
        return {
            "success": True,
            "text": text,
            "error": None
        }
    except sr.UnknownValueError:
        return {
            "success": False,
            "text": "",
            "error": "Speech was unintelligible or no speech was detected."
        }
    except sr.RequestError as e:
        return {
            "success": False,
            "text": "",
            "error": f"Could not request results from Speech Recognition service; check your internet connection. Details: {e}"
        }
    except Exception as e:
        return {
            "success": False,
            "text": "",
            "error": f"An unexpected error occurred during transcription: {str(e)}"
        }

def analyze_speech_metrics(text, audio_path):
    """
    Analyzes speaking speed (WPM) and detects filler words.
    
    Filler words: 'um', 'uh', 'ah', 'like', 'so', 'you know', 'actually', 'basically', 'literally', 'well', 'i mean'
    """
    words = text.split()
    word_count = len(words)
    
    # Calculate WPM
    duration = get_wav_duration(audio_path)
    wpm = 0
    if duration and duration > 0:
        wpm = round((word_count / duration) * 60)
        
    # Detect Filler Words
    # We use regex with word boundaries (\b) to avoid partial matches (e.g., matching "um" in "some")
    filler_patterns = {
        "um": r"\bum\b",
        "uh": r"\buh\b",
        "ah": r"\bah\b",
        "like": r"\blike\b",
        "so": r"\bso\b",
        "you know": r"\byou\s+know\b",
        "actually": r"\bactually\b",
        "basically": r"\bbasically\b",
        "literally": r"\bliterally\b",
        "well": r"\bwell\b",
        "i mean": r"\bi\s+mean\b"
    }
    
    filler_counts = {}
    total_fillers = 0
    
    for word, pattern in filler_patterns.items():
        matches = re.findall(pattern, text.lower())
        count = len(matches)
        if count > 0:
            filler_counts[word] = count
            total_fillers += count
            
    # Calculate filler percentage (ratio of fillers to total words)
    filler_percentage = 0.0
    if word_count > 0:
        filler_percentage = round((total_fillers / word_count) * 100, 1)
        
    # Evaluate speed category
    # Normal conversation speed is typically 110 - 150 WPM
    if wpm == 0:
        speed_category = "N/A"
    elif wpm < 90:
        speed_category = "Too Slow"
    elif wpm <= 150:
        speed_category = "Optimal"
    else:
        speed_category = "Too Fast"
        
    return {
        "duration_seconds": round(duration, 2) if duration else 0.0,
        "word_count": word_count,
        "wpm": wpm,
        "speed_category": speed_category,
        "filler_counts": filler_counts,
        "total_fillers": total_fillers,
        "filler_percentage": filler_percentage
    }
