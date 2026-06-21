import os
from datetime import datetime

def generate_report_text(question, user_text, metrics, feedback):
    """
    Generates a Markdown-formatted interview performance report.
    
    Parameters:
    - question: str (the interview question text)
    - user_text: str (the user's transcribed or typed answer)
    - metrics: dict (the dictionary of computed NLP and speech metrics)
    - feedback: dict (the dictionary of strengths, weak areas, suggestions)
    
    Returns:
    - report_content: str (markdown content)
    """
    now_str = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    is_voice = metrics.get('is_voice', False)
    
    report = f"""# Interview Performance Report
**AI-Based Intelligent Interview Performance Analyzer**
*Generated on: {now_str}*

---

## 1. Executive Summary
* **Selected Question:** "{question}"
* **Response Mode:** {"Speech / Voice Recording" if is_voice else "Direct Text Input"}
* **Overall Predicted Score:** `{feedback['overall_score']}%` 

---

## 2. Quantitative Performance Metrics
* **Answer Word Count:** {metrics['word_count']} words
* **Content Relevance Score:** {int(metrics['relevance_score'] * 100)}%
* **Key Terms Matched:** {metrics['keyword_count']} matched
"""

    if is_voice:
        report += f"""* **Speaking Pace:** {metrics['wpm']} WPM ({metrics['speed_category']})
* **Filler Word Count:** {metrics['total_fillers']} ({metrics['filler_percentage']}% of response)
"""
        if metrics.get('filler_counts'):
            fillers_list = ", ".join([f"'{k}' ({v}x)" for k, v in metrics['filler_counts'].items()])
            report += f"  * *Filler Breakdown:* {fillers_list}\n"
            
    report += f"""* **Grammar & Spelling Score:** {metrics['grammar_score']}/100
"""

    report += "\n---\n\n## 3. Qualitative Assessment & Feedback\n"
    
    report += "### Key Strengths\n"
    for s in feedback['strengths']:
        report += f"* **[Strength]** {s}\n"
        
    if feedback['weak_areas']:
        report += "\n### Weak Areas / Improvement Needs\n"
        for w in feedback['weak_areas']:
            report += f"* **[Improvement]** {w}\n"
            
    report += "\n### Actionable Suggestions\n"
    for sug in feedback['suggestions']:
        report += f"* {sug}\n"
        
    report += f"\n### Expert Tip for this Question\n> {feedback['tips']}\n"
    
    report += "\n---\n\n## 4. Full Transcribed Answer\n"
    report += f"*{user_text}*\n"
    
    report += "\n---\n*End of Report. Keep practicing to build confidence!*"
    
    return report

def save_report_to_file(report_content, filename="interview_report.md"):
    """
    Saves the report content to a file.
    """
    try:
        with open(filename, 'w', encoding='utf-8') as f:
            f.write(report_content)
        return True
    except Exception as e:
        print(f"Error saving report to file: {e}")
        return False
