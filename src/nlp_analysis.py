import re
import ssl
import nltk
from textblob import TextBlob
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Bypass SSL verification for NLTK/urllib downloads (fixes corporate proxy certificate issues)
try:
    ssl._create_default_https_context = ssl._create_unverified_context
except AttributeError:
    pass

# Pre-download required NLTK components quietly
try:
    nltk.download('punkt', quiet=True)
    nltk.download('stopwords', quiet=True)
except Exception as e:
    print(f"Warning: NLTK download failed. Fallback to basic regex tokenization will be used. Error: {e}")

# Predefined database of interview questions, keywords, and ideal responses
INTERVIEW_QUESTIONS = {
    "Tell me about yourself.": {
        "keywords": ["experience", "skills", "background", "role", "project", "team", "achieve", "software", "development", "work"],
        "ideal": "I am a software engineer with several years of experience building reliable web applications. In my previous role, I worked with a cross-functional team to develop scalability-focused projects. I specialize in python and frontend technologies, and I am passionate about solving complex technical challenges.",
        "tips": "Focus on your recent accomplishments, relevant skills, and why you are interested in this career path. Keep it to 1.5 - 2 minutes."
    },
    "What are your greatest strengths?": {
        "keywords": ["problem-solving", "analytical", "communication", "collaborate", "adaptable", "learn", "reliable", "teamwork", "leadership"],
        "ideal": "My greatest strengths are my analytical problem-solving skills and my adaptability. I enjoy collaborating with teammates to resolve complex issues and communicating ideas clearly. I am also quick to learn new technologies and processes, which helps me deliver results efficiently.",
        "tips": "Identify 2-3 strengths that align with the job description. Give concrete examples of how you have demonstrated these strengths in past roles."
    },
    "Why do you want to work at this company?": {
        "keywords": ["growth", "culture", "mission", "align", "innovation", "value", "contribution", "industry", "excited", "impact"],
        "ideal": "I want to work at your company because I am deeply aligned with your mission of driving innovation in the industry. Your company culture encourages continuous growth, and I am excited about the opportunity to contribute my skills to making a meaningful impact on your product line.",
        "tips": "Show that you have researched the company. Discuss how their goals align with your professional goals and values."
    },
    "Describe a difficult work situation and how you handled it.": {
        "keywords": ["challenge", "conflict", "solved", "resolved", "action", "result", "learned", "communication", "listen", "compromise"],
        "ideal": "In my previous job, we faced a major challenge when a critical project deadline was advanced. To resolve this conflict, I took the action to organize a team meeting, listen to concerns, and distribute tasks more effectively. As a result, we delivered the project on time and I learned the importance of proactive communication.",
        "tips": "Use the STAR method: Situation, Task, Action, Result. Highlight the positive outcome and what you learned from the experience."
    },
    "Where do you see yourself in five years?": {
        "keywords": ["career", "goals", "growth", "leadership", "skills", "contribution", "develop", "future", "long-term", "expert"],
        "ideal": "In five years, I see myself growing into a leadership position where I can manage projects and mentor junior developers. I plan to develop my technical skills further to become a subject matter expert, contributing to the long-term success and future growth of the company.",
        "tips": "Show that you are looking for long-term growth with the company. Express your enthusiasm for developing both technical capabilities."
    }
}

def preprocess_text(text):
    """
    Cleans and tokenizes text, converting to lowercase and removing punctuation/stopwords.
    """
    # Lowercase & strip
    text = text.lower().strip()
    
    # Simple regex tokenization if nltk failed, otherwise nltk tokenization
    try:
        from nltk.tokenize import word_tokenize
        tokens = word_tokenize(text)
    except:
        tokens = re.findall(r'\b\w+\b', text)
        
    # Remove punctuation tokens
    tokens = [t for t in tokens if re.match(r'^\w+$', t)]
    
    # Load NLTK stopwords
    try:
        from nltk.corpus import stopwords
        stop_words = set(stopwords.words('english'))
    except:
        # Fallback basic list of English stopwords
        stop_words = set([
            "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "your", "yours", 
            "he", "him", "his", "she", "her", "it", "its", "they", "them", "their", "what", "which", 
            "who", "whom", "this", "that", "am", "is", "are", "was", "were", "be", "been", "being", 
            "have", "has", "had", "having", "do", "does", "did", "doing", "a", "an", "the", "and", 
            "but", "if", "or", "because", "as", "until", "while", "of", "at", "by", "for", "with", 
            "about", "against", "between", "into", "through", "during", "before", "after", "above", 
            "below", "to", "from", "up", "down", "in", "out", "on", "off", "over", "under", "again", 
            "further", "then", "once", "here", "there", "when", "where", "why", "how", "all", "any", 
            "both", "each", "few", "more", "most", "other", "some", "such", "no", "nor", "not", "only", 
            "own", "same", "so", "than", "too", "very", "s", "t", "can", "will", "just", "don", "should", "now"
        ])
        
    # Filter stopwords
    filtered_tokens = [w for w in tokens if w not in stop_words]
    return filtered_tokens

def calculate_relevance_and_keywords(user_answer, question_text):
    """
    Calculates the relevance score (using TF-IDF cosine similarity)
    and the number of target keywords matched.
    """
    question_data = INTERVIEW_QUESTIONS.get(question_text)
    if not question_data:
        return 0.0, 0
        
    ideal_answer = question_data["ideal"]
    target_keywords = question_data["keywords"]
    
    # Compute TF-IDF Cosine Similarity
    relevance_score = 0.0
    if len(user_answer.strip()) > 5:
        try:
            vectorizer = TfidfVectorizer()
            tfidf = vectorizer.fit_transform([user_answer, ideal_answer])
            # cosine_similarity returns a 2D matrix; extract element [0, 1]
            relevance_score = float(cosine_similarity(tfidf[0:1], tfidf[1:2])[0][0])
        except Exception as e:
            print(f"Error calculating TF-IDF: {e}")
            relevance_score = 0.0
            
    # Count keyword matches (case-insensitive checking of stem/substring)
    user_words_clean = set(preprocess_text(user_answer))
    matched_keywords = []
    for kw in target_keywords:
        # Check if keyword matches any clean word in user's response
        for u_word in user_words_clean:
            if kw in u_word or u_word in kw:
                matched_keywords.append(kw)
                break
                
    keyword_count = len(matched_keywords)
    
    return round(relevance_score, 2), keyword_count, matched_keywords

def check_grammar_and_spelling(text):
    """
    Analyzes sentence structure, spelling, capitalization, and punctuation.
    Returns grammar score (0-100) and details on errors.
    """
    if not text.strip():
        return 0, [], 0
        
    typos = 0
    spelling_details = []
    
    # Use TextBlob for spelling check
    try:
        blob = TextBlob(text)
        # Avoid checking numbers/punctuation or short abbreviations
        words = [w for w in blob.words if w.isalpha() and len(w) > 2]
        
        for w in words:
            # check spelling correction suggestions
            corrected = w.correct()
            if corrected.lower() != w.lower():
                # verify if it is indeed a spelling difference
                # TextBlob correct sometimes over-corrects, but it's a good baseline.
                typos += 1
                spelling_details.append({"original": w, "suggested": str(corrected)})
    except Exception as e:
        print(f"Spelling check warning: {e}")
        # fallback - no typos
        pass

    # Simple grammatical structure rule check:
    # 1. Capitalization: Check if sentences start with capital letters
    # 2. Punctuation: Check if sentences end with standard punctuation
    # 3. Sentence Length: Flags run-on sentences (e.g., >35 words without punctuation)
    
    # Split sentences using basic regex (reliable fallback if NLTK tokenizer has issues)
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    sentences = [s for s in sentences if s]
    
    sentence_count = len(sentences)
    capitalization_errors = 0
    punctuation_errors = 0
    run_on_sentences = 0
    
    for s in sentences:
        s_clean = s.strip()
        if not s_clean:
            continue
            
        # Check capitalization of first alphabet character
        first_letter_match = re.search(r'[a-zA-Z]', s_clean)
        if first_letter_match:
            first_idx = first_letter_match.start()
            if not s_clean[first_idx].isupper():
                capitalization_errors += 1
                
        # Check ending punctuation (. or ? or !)
        if s_clean[-1] not in ['.', '?', '!']:
            punctuation_errors += 1
            
        # Check length (run-on sentence rule: > 35 words)
        words_in_sentence = s_clean.split()
        if len(words_in_sentence) > 35:
            run_on_sentences += 1

    # Scoring out of 100
    # Penalty: spelling typo = -5, capitalization error = -3, punctuation error = -3, run-on = -4
    score = 100 - (typos * 4) - (capitalization_errors * 3) - (punctuation_errors * 3) - (run_on_sentences * 4)
    grammar_score = max(30, min(100, score))  # bound between 30 and 100
    
    structure_issues = []
    if capitalization_errors > 0:
        structure_issues.append(f"Found {capitalization_errors} instances of sentences not starting with a capital letter.")
    if punctuation_errors > 0:
        structure_issues.append(f"Found {punctuation_errors} sentences missing terminating punctuation.")
    if run_on_sentences > 0:
        structure_issues.append(f"Identified {run_on_sentences} potentially long, run-on sentences (>35 words). Consider breaking them down.")
        
    return grammar_score, spelling_details, structure_issues

def generate_feedback_report(metrics, ml_predicted_score, question_text):
    """
    Generates tailored feedback reports identifying strengths, weakness, and suggestions.
    """
    strengths = []
    weaknesses = []
    suggestions = []
    
    q_tips = INTERVIEW_QUESTIONS.get(question_text, {}).get("tips", "Answer the question professionally.")
    
    # 1. Evaluate Length
    word_count = metrics["word_count"]
    if word_count < 30:
        weaknesses.append("Your response is too brief. Standard interview answers should be more descriptive.")
        suggestions.append("Expand on your points. Try to include context, your direct actions, and the results achieved.")
    elif word_count <= 180:
        strengths.append("Excellent length! Your answer is concise and within the ideal word count range (50-180 words).")
    else:
        weaknesses.append("Your response is quite long. Long answers can lead to losing the interviewer's attention.")
        suggestions.append("Try to make your points more concise. Focus on key details and avoid rambling.")
        
    # 2. Evaluate Relevance and Keywords
    relevance = metrics["relevance_score"]
    keyword_count = metrics["keyword_count"]
    if relevance >= 0.45:
        strengths.append("High answer relevance: Your answer aligns well with the core topic and ideal response parameters.")
    else:
        weaknesses.append("Low relevance: The content does not directly address the expected criteria of the question.")
        suggestions.append("Carefully read/listen to the question. Make sure to talk about the core themes (e.g. experience, skills, problem-solving).")
        
    if keyword_count >= 4:
        strengths.append(f"Great vocabulary: You used a solid range of key professional terms ({keyword_count} keywords matched).")
    else:
        suggestions.append(f"Incorporate more industry/question-specific keywords. For this question, try terms like: {', '.join(INTERVIEW_QUESTIONS.get(question_text, {}).get('keywords', [])[:5])}.")

    # 3. Evaluate Grammar and Spelling
    grammar = metrics["grammar_score"]
    if grammar >= 85:
        strengths.append("Outstanding language structure: Your spelling and grammar are highly accurate.")
    elif grammar >= 65:
        suggestions.append("Review your grammar and capitalization rules to present a more polished answer.")
    else:
        weaknesses.append("Several language structure errors found (typos or structural punctuation issues).")
        suggestions.append("Slow down and check your wording. Avoid run-on sentences and double check punctuation.")
        
    # 4. Evaluate Speech Metrics if Voice was used
    is_voice = metrics.get("is_voice", False)
    if is_voice:
        wpm = metrics.get("wpm", 0)
        fillers = metrics.get("total_fillers", 0)
        filler_pct = metrics.get("filler_percentage", 0.0)
        
        # WPM
        if wpm >= 100 and wpm <= 150:
            strengths.append(f"Optimal pacing: Your speaking rate of {wpm} WPM is comfortable and easy to follow.")
        elif wpm < 100:
            weaknesses.append(f"Pacing is a bit slow ({wpm} WPM).")
            suggestions.append("Try to speak a bit more dynamically to maintain enthusiasm.")
        else:
            weaknesses.append(f"Pacing is a bit too fast ({wpm} WPM).")
            suggestions.append("Take deep breaths and pause between sentences to let your answers sink in.")
            
        # Fillers
        if filler_pct <= 3.0:
            strengths.append(f"Excellent clarity: You used very few filler words ({filler_pct}% of total speech).")
        elif filler_pct <= 7.0:
            suggestions.append(f"Moderate filler word usage ({fillers} fillers). Try pausing silently instead of saying 'like' or 'um'.")
        else:
            weaknesses.append(f"High filler word count ({fillers} fillers, {filler_pct}% of speech) was detected.")
            suggestions.append("Practice structural speaking. Pause silently when you need to gather your thoughts instead of vocalizing fillers.")

    # General fallback strengths if none are populated
    if not strengths:
        strengths.append("You have completed the mock practice session successfully.")
        
    return {
        "overall_score": ml_predicted_score,
        "strengths": strengths,
        "weak_areas": weaknesses,
        "suggestions": suggestions,
        "tips": q_tips
    }
