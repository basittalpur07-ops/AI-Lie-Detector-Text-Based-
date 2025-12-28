"""
AI Lie Detector (Text-Based) - Experimental Linguistic Analysis Tool
=====================================================================
A production-ready Streamlit application for analyzing linguistic patterns
associated with deception, exaggeration, and emotional manipulation.

Technical Stack: Streamlit + Plotly + NLP Feature Extraction
Author: AI Research Lab | Version: 1.0.0 | License: MIT

DISCLAIMER: This is an experimental tool for educational purposes only.
"""

import streamlit as st
import plotly.graph_objects as go
import pandas as pd
import numpy as np
import re
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

# ============================================================================
# PAGE CONFIGURATION
# ============================================================================

st.set_page_config(
    page_title="AI Lie Detector (Text-Based)",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================================
# LINGUISTIC MARKER DICTIONARIES (Research-Based)
# Based on LIWC categories and deception detection literature
# ============================================================================

DECEPTION_MARKERS = {
    # Distancing language - liars psychologically distance themselves
    "distancing_pronouns": [
        "he", "she", "they", "them", "it", "one", "someone", "people",
        "everyone", "nobody", "anybody", "that person", "those people"
    ],

    # Self-reference (truthful speech has more first-person)
    "self_reference": [
        "i", "me", "my", "myself", "mine", "we", "us", "our", "ourselves"
    ],

    # Cognitive process words (more frequent in truthful speech)
    "cognitive_process": [
        "think", "know", "believe", "understand", "realize", "recognize",
        "consider", "assume", "suppose", "guess", "wonder", "imagine",
        "remember", "recall", "forget", "cause", "because", "therefore",
        "hence", "thus", "reason", "analyze", "evaluate", "conclude"
    ],

    # Certainty words (overconfidence can indicate deception)
    "certainty_absolute": [
        "always", "never", "absolutely", "definitely", "certainly", "surely",
        "undoubtedly", "without doubt", "100%", "guarantee", "swear", "promise",
        "totally", "completely", "entirely", "positively", "unquestionably"
    ],

    # Hedging/uncertainty words
    "hedging_words": [
        "maybe", "perhaps", "possibly", "probably", "might", "could",
        "somewhat", "kind of", "sort of", "i think", "i believe", "i guess",
        "it seems", "apparently", "presumably", "roughly", "approximately"
    ],

    # Negative emotion words (liars express more negative emotions)
    "negative_emotions": [
        "hate", "angry", "upset", "frustrated", "annoyed", "disappointed",
        "sad", "depressed", "anxious", "worried", "scared", "afraid",
        "terrible", "horrible", "awful", "bad", "wrong", "fault", "blame",
        "sorry", "regret", "guilt", "shame", "embarrassed", "hurt", "pain"
    ],

    # Positive emotion words
    "positive_emotions": [
        "love", "happy", "joy", "excited", "pleased", "glad", "grateful",
        "thankful", "wonderful", "amazing", "great", "good", "excellent",
        "fantastic", "awesome", "beautiful", "perfect", "blessed", "proud"
    ],

    # Sensory/perceptual details (truthful accounts have more)
    "sensory_details": [
        "saw", "heard", "felt", "touched", "smelled", "tasted", "looked",
        "sounded", "appeared", "noticed", "observed", "watched", "listened",
        "red", "blue", "green", "loud", "quiet", "soft", "hard", "warm", "cold"
    ],

    # Specific temporal markers (truthful accounts have specific anchors)
    "temporal_specific": [
        "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
        "january", "february", "march", "april", "may", "june", "july", "august",
        "september", "october", "november", "december", "morning", "afternoon",
        "evening", "night", "noon", "midnight", "o'clock", "am", "pm"
    ],

    # Vague temporal references
    "temporal_vague": [
        "sometime", "someday", "eventually", "later", "soon", "recently",
        "a while ago", "once", "back then", "that time", "whenever", "around"
    ],

    # Filler words/hesitation markers (cognitive load indicators)
    "filler_words": [
        "um", "uh", "er", "ah", "like", "you know", "i mean", "basically",
        "actually", "literally", "honestly", "frankly", "truthfully",
        "to be honest", "to tell the truth", "believe me", "trust me"
    ],

    # Justification/over-explanation words
    "justification": [
        "because", "since", "therefore", "so that", "in order to", "the reason",
        "that's why", "which is why", "due to", "owing to", "as a result"
    ],

    # Exclusive words (truthful speech has more exclusive details)
    "exclusive_words": [
        "but", "except", "without", "exclude", "unless", "however",
        "although", "though", "rather", "instead", "otherwise"
    ],

    # Exaggeration markers
    "exaggeration_markers": [
        "extremely", "incredibly", "unbelievably", "insanely", "ridiculously",
        "tremendously", "enormously", "massively", "hugely", "vastly",
        "best ever", "worst ever", "most amazing", "never before", "like never",
        "million times", "forever", "every single", "not even once"
    ],

    # Emotional manipulation phrases
    "manipulation_phrases": [
        "you have to believe me", "i would never", "how could you think",
        "after everything i've done", "you're being paranoid", "you're crazy",
        "that's ridiculous", "i can't believe you would", "you always",
        "you never", "everyone knows", "nobody would", "it's obvious",
        "if you really loved me", "you're making things up", "you're imagining"
    ],

    # Denial patterns
    "denial_patterns": [
        "i didn't", "i never", "i wouldn't", "i couldn't", "not me",
        "wasn't me", "no way", "absolutely not", "of course not",
        "that's not true", "that's a lie", "i swear i didn't"
    ]
}

# Research-based weights for each feature category
FEATURE_WEIGHTS = {
    "distancing_pronouns": {"weight": 0.15, "direction": "deceptive"},
    "self_reference": {"weight": 0.12, "direction": "truthful"},
    "cognitive_process": {"weight": 0.14, "direction": "truthful"},
    "certainty_absolute": {"weight": 0.13, "direction": "deceptive"},
    "hedging_words": {"weight": 0.06, "direction": "neutral"},
    "negative_emotions": {"weight": 0.11, "direction": "deceptive"},
    "positive_emotions": {"weight": 0.05, "direction": "truthful"},
    "sensory_details": {"weight": 0.13, "direction": "truthful"},
    "temporal_specific": {"weight": 0.10, "direction": "truthful"},
    "temporal_vague": {"weight": 0.08, "direction": "deceptive"},
    "filler_words": {"weight": 0.12, "direction": "deceptive"},
    "justification": {"weight": 0.09, "direction": "deceptive"},
    "exclusive_words": {"weight": 0.08, "direction": "truthful"},
    "exaggeration_markers": {"weight": 0.14, "direction": "deceptive"},
    "manipulation_phrases": {"weight": 0.16, "direction": "deceptive"},
    "denial_patterns": {"weight": 0.10, "direction": "neutral"}
}

# ============================================================================
# DATA CLASSES
# ============================================================================

@dataclass
class AnalysisResult:
    """Container for comprehensive analysis results"""
    truth_likelihood: float
    exaggeration_probability: float
    manipulation_score: float
    confidence_level: float
    feature_scores: Dict[str, float]
    highlighted_phrases: List[Dict]
    explanations: List[str]
    word_count: int
    sentence_count: int

# ============================================================================
# NLP ANALYSIS ENGINE
# ============================================================================

class LinguisticAnalyzer:
    """
    Core NLP engine for linguistic deception analysis.
    Implements rule-based feature extraction with weighted scoring.
    """

    def __init__(self):
        self.markers = DECEPTION_MARKERS
        self.weights = FEATURE_WEIGHTS

    def preprocess_text(self, text: str) -> Tuple[str, List[str], List[str]]:
        """Clean and tokenize input text"""
        text_lower = text.lower().strip()
        sentences = re.split(r'[.!?]+', text)
        sentences = [s.strip() for s in sentences if s.strip()]
        words = re.findall(r"\b[a-z']+\b", text_lower)
        return text_lower, words, sentences

    def count_markers(self, text: str, words: List[str], category: str) -> Tuple[int, List[str]]:
        """Count occurrences of linguistic markers in a category"""
        markers = self.markers.get(category, [])
        count = 0
        found = []

        for marker in markers:
            if ' ' in marker:
                occurrences = text.count(marker)
                if occurrences > 0:
                    count += occurrences
                    found.extend([marker] * occurrences)
            else:
                word_count = words.count(marker)
                if word_count > 0:
                    count += word_count
                    found.extend([marker] * word_count)

        return count, found

    def calculate_feature_density(self, count: int, word_count: int) -> float:
        """Calculate normalized feature density per 100 words"""
        if word_count == 0:
            return 0.0
        return (count / word_count) * 100

    def generate_explanations(self, feature_scores: Dict) -> List[str]:
        """Generate human-readable explanations for analysis results"""
        explanations = []

        if feature_scores.get("distancing_pronouns", 0) > 2.0:
            explanations.append(
                "🔴 **High distancing language detected**: The text uses third-person pronouns "
                "and impersonal references more than typical. Research suggests liars often "
                "psychologically distance themselves from their statements."
            )

        if feature_scores.get("self_reference", 0) < 3.0 and feature_scores.get("distancing_pronouns", 0) > 1.5:
            explanations.append(
                "🟡 **Limited self-reference**: First-person pronouns (I, me, my) appear less "
                "frequently than expected. Truthful accounts typically contain more direct self-reference."
            )

        if feature_scores.get("certainty_absolute", 0) > 2.5:
            explanations.append(
                "🔴 **Absolute certainty patterns**: Phrases like 'always', 'never', 'definitely' "
                "appear frequently. Overconfidence can indicate rehearsed or fabricated statements."
            )

        if feature_scores.get("cognitive_process", 0) > 3.0:
            explanations.append(
                "🟢 **Strong cognitive engagement**: Words indicating thinking and reasoning "
                "(think, know, because, realize) suggest authentic mental processing of events."
            )

        if feature_scores.get("sensory_details", 0) > 2.0:
            explanations.append(
                "🟢 **Rich sensory details**: References to what was seen, heard, or felt "
                "are characteristic of genuine memory recall."
            )
        elif feature_scores.get("sensory_details", 0) < 0.5:
            explanations.append(
                "🟡 **Limited sensory details**: The account lacks specific sensory information, "
                "which is often present in truthful recollections."
            )

        if feature_scores.get("exaggeration_markers", 0) > 1.5:
            explanations.append(
                "🔴 **Exaggeration patterns detected**: Intensifiers and superlatives appear "
                "frequently, which may indicate embellishment or emotional manipulation."
            )

        if feature_scores.get("manipulation_phrases", 0) > 0.5:
            explanations.append(
                "🔴 **Emotional manipulation language**: Phrases designed to guilt, deflect, "
                "or shift blame have been detected. These are common in deceptive communication."
            )

        if feature_scores.get("filler_words", 0) > 3.0:
            explanations.append(
                "🟡 **High cognitive load indicators**: Filler words and phrases like 'honestly', "
                "'believe me' appear frequently. This can indicate cognitive effort "
                "associated with constructing narratives."
            )

        if feature_scores.get("temporal_specific", 0) > 1.5:
            explanations.append(
                "🟢 **Specific temporal anchors**: The account includes specific times, dates, "
                "or temporal markers, which are characteristic of genuine memories."
            )
        elif feature_scores.get("temporal_vague", 0) > 1.5:
            explanations.append(
                "🟡 **Vague temporal references**: Time references are imprecise, which can "
                "indicate fabricated or poorly-recalled events."
            )

        if feature_scores.get("negative_emotions", 0) > 3.0:
            explanations.append(
                "🟡 **Elevated negative emotion**: High frequency of negative emotional words. "
                "Research shows liars often express more negative emotions than truth-tellers."
            )

        if not explanations:
            explanations.append(
                "ℹ️ **No strong indicators detected**: The linguistic patterns in this text "
                "do not show strong signals in either direction. This could indicate truth, "
                "or a carefully constructed statement."
            )

        return explanations

    def analyze(self, text: str) -> AnalysisResult:
        """Main analysis function returning comprehensive results"""
        if not text or len(text.strip()) < 10:
            return AnalysisResult(
                truth_likelihood=50.0, exaggeration_probability=0.0,
                manipulation_score=0.0, confidence_level=0.0,
                feature_scores={}, highlighted_phrases=[],
                explanations=["Text too short for meaningful analysis."],
                word_count=0, sentence_count=0
            )

        text_lower, words, sentences = self.preprocess_text(text)
        word_count = len(words)
        sentence_count = len(sentences)

        feature_scores = {}
        highlighted_phrases = []

        for category in self.markers.keys():
            count, found = self.count_markers(text_lower, words, category)
            density = self.calculate_feature_density(count, word_count)
            feature_scores[category] = density

            for phrase in set(found):
                weight_info = self.weights.get(category, {})
                direction = weight_info.get("direction", "neutral")
                highlighted_phrases.append({
                    "phrase": phrase, "category": category,
                    "direction": direction, "count": found.count(phrase)
                })

        # Calculate composite scores
        truthful_score = 0.0
        deceptive_score = 0.0

        for category, density in feature_scores.items():
            weight_info = self.weights.get(category, {"weight": 0.1, "direction": "neutral"})
            weight = weight_info["weight"]
            direction = weight_info["direction"]
            normalized = min(density / 5.0, 1.0)

            if direction == "truthful":
                truthful_score += normalized * weight
            elif direction == "deceptive":
                deceptive_score += normalized * weight

        total_signal = truthful_score + deceptive_score
        truth_likelihood = (truthful_score / total_signal) * 100 if total_signal > 0 else 50.0

        length_factor = min(word_count / 50, 1.0)

        exaggeration_probability = min(
            (feature_scores.get("exaggeration_markers", 0) * 15 +
             feature_scores.get("certainty_absolute", 0) * 10) * length_factor, 100.0
        )

        manipulation_score = min(
            (feature_scores.get("manipulation_phrases", 0) * 25 +
             feature_scores.get("negative_emotions", 0) * 5) * length_factor, 100.0
        )

        confidence_level = min(total_signal * 100 * length_factor, 85.0)
        explanations = self.generate_explanations(feature_scores)

        return AnalysisResult(
            truth_likelihood=round(truth_likelihood, 1),
            exaggeration_probability=round(exaggeration_probability, 1),
            manipulation_score=round(manipulation_score, 1),
            confidence_level=round(confidence_level, 1),
            feature_scores=feature_scores,
            highlighted_phrases=highlighted_phrases,
            explanations=explanations,
            word_count=word_count,
            sentence_count=sentence_count
        )

# ============================================================================
# VISUALIZATION FUNCTIONS
# ============================================================================

def create_gauge_chart(value: float, title: str, color_scheme: str = "truth") -> go.Figure:
    """Create a Plotly gauge chart for displaying probability scores"""

    if color_scheme == "truth":
        bar_color = f"rgb({int(255 - value * 2.55)}, {int(value * 2.55)}, 100)"
        steps = [
            {"range": [0, 30], "color": "rgba(255, 99, 71, 0.3)"},
            {"range": [30, 50], "color": "rgba(255, 165, 0, 0.3)"},
            {"range": [50, 70], "color": "rgba(255, 255, 0, 0.3)"},
            {"range": [70, 100], "color": "rgba(144, 238, 144, 0.3)"}
        ]
    elif color_scheme == "warning":
        bar_color = f"rgb({int(value * 2.55)}, {int(255 - value * 2.55)}, 100)"
        steps = [
            {"range": [0, 25], "color": "rgba(144, 238, 144, 0.3)"},
            {"range": [25, 50], "color": "rgba(255, 255, 0, 0.3)"},
            {"range": [50, 75], "color": "rgba(255, 165, 0, 0.3)"},
            {"range": [75, 100], "color": "rgba(255, 99, 71, 0.3)"}
        ]
    else:
        bar_color = "rgb(100, 149, 237)"
        steps = [
            {"range": [0, 25], "color": "rgba(200, 200, 200, 0.3)"},
            {"range": [25, 50], "color": "rgba(150, 150, 200, 0.3)"},
            {"range": [50, 75], "color": "rgba(100, 149, 237, 0.3)"},
            {"range": [75, 100], "color": "rgba(65, 105, 225, 0.3)"}
        ]

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value,
        domain={"x": [0, 1], "y": [0, 1]},
        title={"text": title, "font": {"size": 14}},
        number={"suffix": "%", "font": {"size": 28}},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "darkgray"},
            "bar": {"color": bar_color, "thickness": 0.75},
            "bgcolor": "white",
            "borderwidth": 2,
            "bordercolor": "gray",
            "steps": steps,
            "threshold": {"line": {"color": "black", "width": 4}, "thickness": 0.75, "value": value}
        }
    ))

    fig.update_layout(
        height=220, margin={"t": 50, "b": 20, "l": 30, "r": 30},
        paper_bgcolor="rgba(0,0,0,0)", font={"color": "white"}
    )
    return fig


def create_feature_heatmap(result1: AnalysisResult, result2: Optional[AnalysisResult] = None) -> go.Figure:
    """Create heatmap comparing linguistic feature densities"""

    categories = [
        "self_reference", "cognitive_process", "sensory_details", 
        "temporal_specific", "certainty_absolute", "hedging_words",
        "negative_emotions", "filler_words", "exaggeration_markers",
        "manipulation_phrases", "distancing_pronouns"
    ]

    labels = [
        "Self-Reference", "Cognitive Process", "Sensory Details",
        "Temporal Specificity", "Absolute Certainty", "Hedging",
        "Negative Emotions", "Filler Words", "Exaggeration",
        "Manipulation", "Distancing Language"
    ]

    if result2:
        z = [[result1.feature_scores.get(cat, 0), result2.feature_scores.get(cat, 0)] for cat in categories]
        x_labels = ["Statement 1", "Statement 2"]
    else:
        z = [[result1.feature_scores.get(cat, 0)] for cat in categories]
        x_labels = ["Statement"]

    fig = go.Figure(data=go.Heatmap(
        z=z, x=x_labels, y=labels, colorscale="RdYlGn_r",
        showscale=True, colorbar={"title": "Density<br>(per 100 words)"}
    ))

    fig.update_layout(
        title="Linguistic Feature Density Heatmap", height=400,
        margin={"t": 60, "b": 40, "l": 150, "r": 40},
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font={"color": "white"}
    )
    return fig


def create_emotion_confidence_scatter(result: AnalysisResult) -> go.Figure:
    """Create emotion vs confidence quadrant analysis plot"""

    pos_emotion = result.feature_scores.get("positive_emotions", 0)
    neg_emotion = result.feature_scores.get("negative_emotions", 0)
    total_emotion = pos_emotion + neg_emotion
    certainty = result.feature_scores.get("certainty_absolute", 0)

    emotion_val = min(total_emotion, 10)
    confidence_val = min(certainty * 2, 10)

    fig = go.Figure()

    # Background quadrant zones
    fig.add_shape(type="rect", x0=0, y0=0, x1=5, y1=5, fillcolor="rgba(144, 238, 144, 0.2)", line={"width": 0})
    fig.add_shape(type="rect", x0=5, y0=5, x1=10, y1=10, fillcolor="rgba(255, 99, 71, 0.2)", line={"width": 0})
    fig.add_shape(type="rect", x0=0, y0=5, x1=5, y1=10, fillcolor="rgba(255, 255, 0, 0.2)", line={"width": 0})
    fig.add_shape(type="rect", x0=5, y0=0, x1=10, y1=5, fillcolor="rgba(255, 165, 0, 0.2)", line={"width": 0})

    fig.add_trace(go.Scatter(
        x=[emotion_val], y=[confidence_val], mode="markers+text",
        marker={"size": 20, "color": "red", "symbol": "star"},
        text=["Statement"], textposition="top center", name="Current Statement"
    ))

    fig.add_annotation(x=2.5, y=2.5, text="Calm & Uncertain<br>(Neutral)", showarrow=False, font={"size": 9, "color": "gray"})
    fig.add_annotation(x=7.5, y=7.5, text="Emotional & Overconfident<br>(High Risk)", showarrow=False, font={"size": 9, "color": "gray"})
    fig.add_annotation(x=2.5, y=7.5, text="Calm & Confident<br>(Authentic)", showarrow=False, font={"size": 9, "color": "gray"})
    fig.add_annotation(x=7.5, y=2.5, text="Emotional & Uncertain<br>(Stress)", showarrow=False, font={"size": 9, "color": "gray"})

    fig.update_layout(
        title="Emotion vs Confidence Analysis",
        xaxis_title="Emotional Intensity →", yaxis_title="Confidence Level →",
        xaxis={"range": [0, 10]}, yaxis={"range": [0, 10]},
        height=350, showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(30,30,30,0.5)", font={"color": "white"}
    )
    return fig


def highlight_text(text: str, phrases: List[Dict]) -> str:
    """Generate HTML with color-coded highlighted phrases"""
    if not phrases:
        return text

    highlighted = text
    sorted_phrases = sorted(phrases, key=lambda x: len(x["phrase"]), reverse=True)

    for item in sorted_phrases:
        phrase = item["phrase"]
        direction = item["direction"]

        if direction == "deceptive":
            color, label = "#ff6b6b", "⚠️"
        elif direction == "truthful":
            color, label = "#51cf66", "✓"
        else:
            color, label = "#ffd43b", "•"

        pattern = re.compile(re.escape(phrase), re.IGNORECASE)
        replacement = f'<span style="background-color: {color}; padding: 2px 4px; border-radius: 3px; color: black;" title="{item["category"]}">{label} \g<0></span>'
        highlighted = pattern.sub(replacement, highlighted, count=1)

    return highlighted

# ============================================================================
# STREAMLIT UI
# ============================================================================

def main():
    # Custom CSS styling
    st.markdown("""
    <style>
    .main-header {
        text-align: center; padding: 20px;
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        border-radius: 10px; margin-bottom: 20px;
    }
    .disclaimer-box {
        background-color: #fff3cd; border: 1px solid #ffc107;
        border-radius: 10px; padding: 15px; margin: 10px 0; color: #856404;
    }
    .explanation-box {
        background-color: rgba(255,255,255,0.1);
        border-radius: 10px; padding: 15px; margin: 10px 0;
    }
    </style>
    """, unsafe_allow_html=True)

    # Header
    st.markdown("""
    <div class="main-header">
        <h1>🔍 AI Lie Detector (Text-Based)</h1>
        <p style="color: #aaa; font-size: 1.1em;">Experimental Linguistic Analysis Tool</p>
    </div>
    """, unsafe_allow_html=True)

    # Ethical Disclaimer
    st.markdown("""
    <div class="disclaimer-box">
        <strong>⚠️ IMPORTANT DISCLAIMER</strong><br><br>
        This tool is <strong>experimental</strong> and for <strong>educational/research purposes only</strong>. 
        It analyzes linguistic patterns based on published deception detection research, but:
        <ul>
            <li>❌ It does NOT provide definitive truth/lie determination</li>
            <li>❌ It should NEVER be used for legal, employment, or relationship decisions</li>
            <li>❌ Accuracy varies significantly based on context, culture, and individual differences</li>
            <li>❌ No text is stored or logged by this application</li>
        </ul>
        <strong>Human language is complex</strong> – nervous truth-tellers may show "deceptive" patterns, 
        and skilled liars may appear "truthful." Use responsibly and ethically.
    </div>
    """, unsafe_allow_html=True)

    # Initialize analyzer
    analyzer = LinguisticAnalyzer()

    # Sidebar configuration
    with st.sidebar:
        st.header("⚙️ Analysis Options")
        mode = st.radio("Analysis Mode", ["Single Statement", "Compare Two Statements"])

        st.divider()
        st.header("📊 Display Options")
        show_heatmap = st.checkbox("Show Feature Heatmap", value=True)
        show_emotion_plot = st.checkbox("Show Emotion-Confidence Plot", value=True)
        show_highlights = st.checkbox("Highlight Suspicious Phrases", value=True)

        st.divider()
        st.header("ℹ️ About the Algorithm")
        st.markdown("""
        **Research Basis:**
        - LIWC linguistic categories
        - Cognitive load theory
        - Reality monitoring framework
        - Emotion leakage patterns

        **Version:** 1.0.0 (Experimental)
        """)

    # Main content
    if mode == "Single Statement":
        st.subheader("📝 Enter Statement for Analysis")

        text_input = st.text_area(
            "Paste the statement or confession below:",
            height=180, placeholder="Enter a statement, confession, explanation, or any text to analyze..."
        )

        col1, col2, col3 = st.columns([1, 1, 1])
        with col2:
            analyze_button = st.button("🔍 Analyze Statement", use_container_width=True, type="primary")

        if analyze_button and text_input:
            with st.spinner("Analyzing linguistic patterns..."):
                result = analyzer.analyze(text_input)

            st.divider()
            st.subheader("📊 Analysis Results")

            col1, col2 = st.columns(2)
            with col1:
                st.metric("Word Count", result.word_count)
            with col2:
                st.metric("Sentence Count", result.sentence_count)

            # Gauge charts
            st.markdown("### Probability Meters")
            col1, col2, col3, col4 = st.columns(4)

            with col1:
                st.plotly_chart(create_gauge_chart(result.truth_likelihood, "Truth Likelihood", "truth"), use_container_width=True)
            with col2:
                st.plotly_chart(create_gauge_chart(result.exaggeration_probability, "Exaggeration", "warning"), use_container_width=True)
            with col3:
                st.plotly_chart(create_gauge_chart(result.manipulation_score, "Manipulation", "warning"), use_container_width=True)
            with col4:
                st.plotly_chart(create_gauge_chart(result.confidence_level, "AI Confidence", "neutral"), use_container_width=True)

            # Highlighted text
            if show_highlights and result.highlighted_phrases:
                st.markdown("### 🔦 Highlighted Markers")
                st.markdown(f"""
                <div style="background-color: rgba(0,0,0,0.3); padding: 20px; border-radius: 10px; font-size: 16px; line-height: 1.8;">
                {highlight_text(text_input, result.highlighted_phrases)}
                </div>
                <p style="font-size: 12px; color: #aaa; margin-top: 10px;">
                    🔴 Deceptive indicators | 🟢 Truthful indicators | 🟡 Neutral markers
                </p>
                """, unsafe_allow_html=True)

            # Visualizations
            if show_heatmap:
                st.markdown("### 🌡️ Feature Analysis")
                st.plotly_chart(create_feature_heatmap(result), use_container_width=True)

            if show_emotion_plot:
                st.markdown("### 💭 Emotion vs Confidence")
                st.plotly_chart(create_emotion_confidence_scatter(result), use_container_width=True)

            # Explanations panel
            st.markdown("### 🤔 Why AI Thinks This")
            for explanation in result.explanations:
                st.markdown(f'<div class="explanation-box">{explanation}</div>', unsafe_allow_html=True)

            # Detailed scores
            with st.expander("📈 Detailed Feature Scores"):
                scores_df = pd.DataFrame([
                    {"Feature": k.replace("_", " ").title(), 
                     "Density (per 100 words)": round(v, 2),
                     "Direction": FEATURE_WEIGHTS.get(k, {}).get("direction", "neutral").title()}
                    for k, v in result.feature_scores.items()
                ]).sort_values("Density (per 100 words)", ascending=False)
                st.dataframe(scores_df, use_container_width=True, hide_index=True)

    else:  # Compare Two Statements
        st.subheader("📝 Compare Two Statements")

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Statement 1**")
            text1 = st.text_area("First statement:", height=180, key="text1")
        with col2:
            st.markdown("**Statement 2**")
            text2 = st.text_area("Second statement:", height=180, key="text2")

        col1, col2, col3 = st.columns([1, 1, 1])
        with col2:
            compare_button = st.button("🔍 Compare Statements", use_container_width=True, type="primary")

        if compare_button and text1 and text2:
            with st.spinner("Analyzing and comparing..."):
                result1 = analyzer.analyze(text1)
                result2 = analyzer.analyze(text2)

            st.divider()
            st.subheader("📊 Comparison Results")

            col1, col2 = st.columns(2)
            with col1:
                st.markdown("#### Statement 1")
                st.plotly_chart(create_gauge_chart(result1.truth_likelihood, "Truth Likelihood", "truth"), use_container_width=True)
                c1, c2 = st.columns(2)
                c1.metric("Exaggeration", f"{result1.exaggeration_probability}%")
                c2.metric("Manipulation", f"{result1.manipulation_score}%")

            with col2:
                st.markdown("#### Statement 2")
                st.plotly_chart(create_gauge_chart(result2.truth_likelihood, "Truth Likelihood", "truth"), use_container_width=True)
                c1, c2 = st.columns(2)
                c1.metric("Exaggeration", f"{result2.exaggeration_probability}%")
                c2.metric("Manipulation", f"{result2.manipulation_score}%")

            st.markdown("### 🌡️ Feature Comparison Heatmap")
            st.plotly_chart(create_feature_heatmap(result1, result2), use_container_width=True)

            st.markdown("### 📊 Score Comparison")
            comparison_df = pd.DataFrame({
                "Metric": ["Truth Likelihood", "Exaggeration", "Manipulation", "Word Count", "AI Confidence"],
                "Statement 1": [f"{result1.truth_likelihood}%", f"{result1.exaggeration_probability}%", 
                               f"{result1.manipulation_score}%", result1.word_count, f"{result1.confidence_level}%"],
                "Statement 2": [f"{result2.truth_likelihood}%", f"{result2.exaggeration_probability}%",
                               f"{result2.manipulation_score}%", result2.word_count, f"{result2.confidence_level}%"]
            })
            st.dataframe(comparison_df, use_container_width=True, hide_index=True)

            col1, col2 = st.columns(2)
            with col1:
                st.markdown("#### Statement 1 Analysis")
                for exp in result1.explanations:
                    st.markdown(exp)
            with col2:
                st.markdown("#### Statement 2 Analysis")
                for exp in result2.explanations:
                    st.markdown(exp)

    # Footer
    st.divider()
    st.markdown("""
    <div style="text-align: center; color: #666; font-size: 12px; padding: 20px;">
        <p><strong>AI Lie Detector v1.0.0</strong> | Experimental Research Tool</p>
        <p>Built with Streamlit, Plotly, and NLP-based linguistic analysis</p>
        <p>⚠️ Not for legal, employment, or diagnostic use. No data is stored.</p>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()