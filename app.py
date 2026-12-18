import io
import json
import os
import re
import sqlite3
import uuid
import wave
from collections import Counter
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import streamlit as st
from vosk import KaldiRecognizer, Model


# =========================================================
# CONFIGURATION
# =========================================================
st.set_page_config(page_title="Articulate", page_icon="🎙️", layout="wide")
DB_NAME = "articulate.db"
MODEL_PATH = "vosk-model-small-en-in-0.4"

FILLER_PATTERNS = {
    "um": r"\bum+\b",
    "uh": r"\buh+\b",
    "er": r"\ber+\b",
    "ah": r"\bah+\b",
    "basically": r"\bbasically\b",
    "actually": r"\bactually\b",
    "literally": r"\bliterally\b",
    "you know": r"\byou know\b",
    "I mean": r"\bi mean\b",
}
COMMON_WORDS = {
    "the", "a", "an", "and", "or", "but", "if", "then", "is", "am", "are",
    "was", "were", "be", "been", "being", "to", "of", "in", "on", "at",
    "for", "from", "with", "by", "as", "it", "this", "that", "these",
    "those", "i", "you", "he", "she", "we", "they", "me", "my", "your",
    "our", "their", "his", "her", "them", "us", "do", "does", "did",
    "have", "has", "had", "will", "would", "can", "could", "should",
    "may", "might", "must", "not", "no", "yes", "so", "very", "just",
    "than", "too", "also", "there", "here", "what", "when", "where",
    "who", "which", "why", "how", "because", "about", "into", "up",
    "down", "out", "then", "than",
}


# =========================================================
# DATABASE (includes safe migration for an existing database)
# =========================================================
def init_database():
    with sqlite3.connect(DB_NAME) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS recordings (
                id TEXT PRIMARY KEY,
                date TEXT,
                transcript TEXT,
                word_count INTEGER,
                wpm REAL,
                duration REAL,
                audio BLOB,
                coach_score REAL,
                coach_json TEXT,
                practice_mode TEXT
            )
        """)
        columns = {
            row[1] for row in conn.execute("PRAGMA table_info(recordings)")
        }
        migrations = {
            "coach_score": "REAL",
            "coach_json": "TEXT",
            "practice_mode": "TEXT",
        }
        for column, definition in migrations.items():
            if column not in columns:
                conn.execute(
                    f"ALTER TABLE recordings ADD COLUMN {column} {definition}"
                )
        conn.commit()


def save_recording(recording):
    recording_id = str(uuid.uuid4())
    recording_date = datetime.now().strftime("%d %b %Y, %I:%M %p")
    coach_json = json.dumps(recording.get("coach_report", {}))
    with sqlite3.connect(DB_NAME) as conn:
        conn.execute("""
            INSERT INTO recordings
            (id, date, transcript, word_count, wpm, duration, audio,
             coach_score, coach_json, practice_mode)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            recording_id, recording_date, recording["transcript"],
            recording["word_count"], recording["wpm"], recording["duration"],
            sqlite3.Binary(recording["audio"]),
            recording.get("coach_report", {}).get("score"),
            coach_json, recording.get("practice_mode", "Free Speaking")
        ))
        conn.commit()
    return recording_id


def load_recordings():
    with sqlite3.connect(DB_NAME) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute("""
            SELECT id, date, transcript, word_count, wpm, duration, audio,
                   coach_score, coach_json, practice_mode
            FROM recordings ORDER BY rowid DESC
        """).fetchall()
    return [dict(row) for row in rows]


def delete_recording(recording_id):
    with sqlite3.connect(DB_NAME) as conn:
        conn.execute("DELETE FROM recordings WHERE id = ?", (recording_id,))
        conn.commit()


init_database()


# =========================================================
# SPEECH RECOGNITION
# =========================================================
@st.cache_resource
def load_speech_model():
    if not os.path.isdir(MODEL_PATH):
        raise FileNotFoundError(
            f"Vosk model folder not found: {MODEL_PATH}. "
            "Place the model folder next to app.py."
        )
    return Model(MODEL_PATH)


def transcribe_audio(audio_file):
    audio_bytes = audio_file.getvalue()
    try:
        with wave.open(io.BytesIO(audio_bytes), "rb") as wav_file:
            channels = wav_file.getnchannels()
            sample_width = wav_file.getsampwidth()
            sample_rate = wav_file.getframerate()
            if wav_file.getcomptype() != "NONE":
                raise ValueError("Compressed WAV files are not supported.")
            frames = wav_file.readframes(wav_file.getnframes())
    except (wave.Error, EOFError) as exc:
        raise ValueError("The recording is not a valid WAV file.") from exc

    if sample_width != 2:
        raise ValueError("Expected 16-bit PCM audio.")
    if sample_rate <= 0:
        raise ValueError("Invalid audio sample rate.")

    if channels == 2:
        samples = np.frombuffer(frames, dtype=np.int16).reshape(-1, 2)
        frames = np.mean(samples.astype(np.float32), axis=1).astype(np.int16).tobytes()
    elif channels != 1:
        raise ValueError("Only mono or stereo recordings are supported.")

    duration = len(frames) / (sample_rate * 2)
    if duration <= 0:
        raise ValueError("The recording is empty.")

    recognizer = KaldiRecognizer(load_speech_model(), sample_rate)
    recognizer.SetWords(True)
    chunk_size = 4000
    for start in range(0, len(frames), chunk_size):
        recognizer.AcceptWaveform(frames[start:start + chunk_size])

    # Include both intermediate and final recognizer results so long recordings
    # do not lose words from completed chunks.
    recognizer = KaldiRecognizer(load_speech_model(), sample_rate)
    recognizer.SetWords(True)
    parts = []
    timings = []
    for start in range(0, len(frames), chunk_size):
        chunk = frames[start:start + chunk_size]
        if recognizer.AcceptWaveform(chunk):
            part = json.loads(recognizer.Result())
            if part.get("text"):
                parts.append(part["text"])
            timings.extend([
                {"word": w["word"], "start": float(w["start"]), "end": float(w["end"])}
                for w in part.get("result", [])
                if all(k in w for k in ("word", "start", "end"))
            ])
    final = json.loads(recognizer.FinalResult())
    if final.get("text"):
        parts.append(final["text"])
    timings.extend([
        {"word": w["word"], "start": float(w["start"]), "end": float(w["end"])}
        for w in final.get("result", [])
        if all(k in w for k in ("word", "start", "end"))
    ])

    transcript = " ".join(parts).strip()
    word_count = len(tokenize_text(transcript))
    wpm = round(word_count / (duration / 60)) if duration else 0
    return {
        "transcript": transcript,
        "word_count": word_count,
        "duration": round(duration, 2),
        "wpm": wpm,
        "word_timings": timings,
    }


# =========================================================
# TEXT AND SPEECH ANALYSIS
# =========================================================
def tokenize_text(text):
    return re.findall(r"[a-zA-Z]+(?:'[a-zA-Z]+)?", (text or "").lower())


def analyze_fillers(transcript):
    text = (transcript or "").lower()
    counts = {
        name: len(re.findall(pattern, text))
        for name, pattern in FILLER_PATTERNS.items()
    }
    counts = {name: count for name, count in counts.items() if count}
    return {"total": sum(counts.values()), "details": counts}


def analyze_vocabulary(transcript):
    words = tokenize_text(transcript)
    if not words:
        return {"unique_words": 0, "vocabulary_ratio": 0.0,
                "repeated_words": [], "content_word_variety": 0.0}
    counts = Counter(words)
    ratio = round(len(counts) / len(words) * 100, 1)
    content_words = [w for w in words if w not in COMMON_WORDS]
    content_unique = len(set(content_words))
    content_ratio = round(content_unique / len(content_words) * 100, 1) if content_words else 0.0
    repeated = [(word, count) for word, count in counts.most_common() if count > 1]
    return {
        "unique_words": len(counts),
        "vocabulary_ratio": ratio,
        "repeated_words": repeated[:10],
        "content_word_variety": content_ratio,
    }


def analyze_repetitions(transcript):
    words = tokenize_text(transcript)
    return [words[i] for i in range(1, len(words)) if words[i] == words[i - 1]]


def analyze_fluency(word_timings, duration, word_count):
    pauses = []
    valid = sorted(word_timings, key=lambda x: x["start"])
    for index in range(1, len(valid)):
        gap = valid[index]["start"] - valid[index - 1]["end"]
        if gap >= 0.7:
            pauses.append({
                "after_word": valid[index - 1]["word"],
                "before_word": valid[index]["word"],
                "duration": round(gap, 2),
            })

    total_pause = sum(p["duration"] for p in pauses)
    # This is an estimate: only gaps between recognised words are measured.
    measured_speaking_time = max(duration - total_pause, 0)
    rate = round(word_count / (measured_speaking_time / 60)) if measured_speaking_time > 0 else 0
    ppm = round(len(pauses) / (duration / 60), 1) if duration > 0 else 0
    pace_score = max(0, 100 - abs(rate - 130) * 0.6) if rate else 0
    pause_score = max(0, 100 - ppm * 12)
    score = round(pace_score * 0.6 + pause_score * 0.4)
    return {
        "pause_count": len(pauses),
        "total_pause_time": round(total_pause, 2),
        "longest_pause": max([p["duration"] for p in pauses], default=0),
        "speaking_rate": rate,
        "pauses_per_minute": ppm,
        "fluency_score": score,
        "pauses": pauses,
    }


def build_coach_report(analysis):
    transcript = analysis["transcript"]
    count = analysis["word_count"]
    wpm = analysis["wpm"]
    duration = analysis["duration"]
    fillers = analyze_fillers(transcript)
    vocab = analyze_vocabulary(transcript)
    repetitions = analyze_repetitions(transcript)
    fluency = analyze_fluency(analysis.get("word_timings", []), duration, count)

    if count == 0:
        return {
            "score": 0, "strengths": [],
            "improvements": ["No clear speech was recognised. Try recording again in a quiet room."],
            "exercises": ["Record a 30-second response while speaking close to the microphone."],
            "fillers": fillers, "vocabulary": vocab,
            "repetitions": repetitions, "fluency": fluency,
            "score_note": "Not enough recognised speech to calculate a meaningful score.",
        }

    # Transparent heuristic score, not an externally validated measure.
    pace_score = max(0, 100 - abs(wpm - 130) * 0.6)
    filler_rate = fillers["total"] / max(count, 1) * 100
    filler_score = max(0, 100 - filler_rate * 12)
    vocab_score = min(100, vocab["vocabulary_ratio"] * 1.5)
    score = round(
        pace_score * 0.30
        + filler_score * 0.30
        + fluency["fluency_score"] * 0.25
        + vocab_score * 0.15
    )

    strengths = []
    improvements = []
    exercises = []

    if 100 <= wpm <= 160:
        strengths.append("Your overall speaking pace is within the broad practice target of 100–160 WPM.")
    elif wpm < 100:
        improvements.append("Your estimated pace is slower than the practice target. Try a steady rhythm without rushing.")
        exercises.append("Read a short paragraph twice, aiming for a smooth, comfortable rhythm.")
    else:
        improvements.append("Your estimated pace is fast. Add short pauses between complete thoughts.")
        exercises.append("Speak for 45 seconds and pause briefly after each sentence.")

    if fillers["total"] == 0:
        strengths.append("No tracked filler expressions were found in the recognised transcript.")
    else:
        improvements.append(
            f"{fillers['total']} tracked filler expression(s) were detected "
            f"({', '.join(fillers['details'].keys())}). Try replacing them with a silent pause."
        )
        exercises.append("Speak for 60 seconds about a familiar topic. When you feel a filler coming, pause silently instead.")

    if fluency["pause_count"] <= 3:
        strengths.append("Few long gaps between recognised words were detected.")
    else:
        improvements.append(f"{fluency['pause_count']} gaps of at least 0.7 seconds were detected. Some pauses are natural; practise grouping words into phrases.")
        exercises.append("Read aloud in short meaning groups, pausing at punctuation rather than mid-phrase.")

    if vocab["vocabulary_ratio"] >= 65:
        strengths.append("Your transcript shows a good amount of word variety for this sample.")
    else:
        improvements.append("Some words or expressions recur frequently. Consider using more precise alternatives where they fit naturally.")
        exercises.append("Choose three repeated content words and practise expressing the same idea using suitable alternatives.")

    if repetitions:
        improvements.append("Consecutive repeated words were found: " + ", ".join(repetitions[:5]) + ". Check whether these were intentional or recognition errors.")

    if duration < 15:
        improvements.append("This was a short sample. A 30–60 second recording will provide more useful coaching insights.")

    if not exercises:
        exercises.append("Try a one-minute impromptu talk and compare the next recording with this one.")

    return {
        "score": score,
        "strengths": strengths[:4],
        "improvements": improvements[:5],
        "exercises": exercises[:4],
        "fillers": fillers,
        "vocabulary": vocab,
        "repetitions": repetitions,
        "fluency": fluency,
        "score_note": "Experimental coaching score based on pace, tracked fillers, pause gaps and transcript vocabulary variety. It is not a validated measure of speaking ability.",
    }


def compare_reading(reference_text, spoken_text):
    reference_words = tokenize_text(reference_text)
    spoken_words = tokenize_text(spoken_text)
    n, m = len(reference_words), len(spoken_words)
    if n == 0:
        return {"accuracy": 0, "correct": 0, "skipped": [], "substitutions": [],
                "extra": [], "repeated": [], "comparison": [],
                "reference_count": 0, "spoken_count": m, "total_errors": 0}
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if reference_words[i - 1] == spoken_words[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)

    i, j = n, m
    comparison, skipped, substitutions, extra = [], [], [], []
    while i > 0 or j > 0:
        if i > 0 and j > 0 and reference_words[i - 1] == spoken_words[j - 1] and dp[i][j] == dp[i - 1][j - 1]:
            comparison.append({"Expected": reference_words[i - 1], "Recognised": spoken_words[j - 1], "Result": "Correct"})
            i -= 1; j -= 1
        elif i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + 1:
            substitutions.append({"expected": reference_words[i - 1], "recognised": spoken_words[j - 1]})
            comparison.append({"Expected": reference_words[i - 1], "Recognised": spoken_words[j - 1], "Result": "Substituted"})
            i -= 1; j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            skipped.append(reference_words[i - 1])
            comparison.append({"Expected": reference_words[i - 1], "Recognised": "—", "Result": "Skipped"})
            i -= 1
        else:
            extra.append(spoken_words[j - 1])
            comparison.append({"Expected": "—", "Recognised": spoken_words[j - 1], "Result": "Extra"})
            j -= 1
    comparison.reverse()
    correct = sum(x["Result"] == "Correct" for x in comparison)
    repeated = [spoken_words[k] for k in range(1, len(spoken_words)) if spoken_words[k] == spoken_words[k - 1]]
    errors = len(skipped) + len(substitutions) + len(extra)
    return {
        "accuracy": round(correct / n * 100, 1), "correct": correct,
        "skipped": skipped, "substitutions": substitutions, "extra": extra,
        "repeated": repeated, "comparison": comparison,
        "reference_count": n, "spoken_count": m, "total_errors": errors,
    }


# =========================================================
# FEEDBACK AND DISPLAY
# =========================================================
def display_coach_report(report):
    st.subheader("🧑‍🏫 Your Personal Speech Coach")
    st.write("A practical summary of what went well and what to practise next.")
    c1, c2, c3 = st.columns(3)
    c1.metric("Coaching Score", f'{report["score"]}/100')
    c2.metric("Tracked Fillers", report["fillers"]["total"])
    c3.metric("Vocabulary Variety", f'{report["vocabulary"]["vocabulary_ratio"]}%')
    st.progress(max(0, min(report["score"] / 100, 1)))
    st.caption(report["score_note"])

    left, right = st.columns(2)
    with left:
        st.markdown("#### 🌟 Your strengths")
        if report["strengths"]:
            for item in report["strengths"]:
                st.success(item)
        else:
            st.info("Record a longer sample to identify strengths.")
    with right:
        st.markdown("#### 🎯 Areas to improve")
        if report["improvements"]:
            for item in report["improvements"]:
                st.warning(item)
        else:
            st.success("No major improvement area was flagged in this sample.")

    st.markdown("#### 🏋️ Your next practice exercises")
    for number, exercise in enumerate(report["exercises"], 1):
        st.write(f"**{number}.** {exercise}")

    if report["fillers"]["details"]:
        st.markdown("#### Filler word breakdown")
        st.dataframe(
            pd.DataFrame(list(report["fillers"]["details"].items()),
                         columns=["Expression", "Count"]),
            use_container_width=True, hide_index=True
        )
    if report["vocabulary"]["repeated_words"]:
        st.markdown("#### Frequently repeated words")
        st.dataframe(
            pd.DataFrame(report["vocabulary"]["repeated_words"],
                         columns=["Word", "Occurrences"]),
            use_container_width=True, hide_index=True
        )


def display_fluency(fluency):
    st.subheader("⏱️ Fluency and pause analysis")
    c1, c2, c3 = st.columns(3)
    c1.metric("Pause gaps (≥0.7 sec)", fluency["pause_count"])
    c2.metric("Estimated speaking rate", f'{fluency["speaking_rate"]} WPM')
    c3.metric("Longest detected gap", f'{fluency["longest_pause"]} sec')
    if fluency["pauses"]:
        st.dataframe(pd.DataFrame([
            {"After": p["after_word"], "Before": p["before_word"], "Gap (sec)": p["duration"]}
            for p in fluency["pauses"]
        ]), use_container_width=True, hide_index=True)
    else:
        st.success("No gaps of 0.7 seconds or longer were detected between recognised words.")
    st.caption("Only gaps between recognised words are measured. Pauses at the beginning/end of a recording may not be included.")


def display_reading_intelligence(reference_text, transcript):
    st.divider()
    st.subheader("📖 Read Aloud Intelligence")
    if not reference_text.strip():
        st.warning("Enter or load a passage before recording to use Read Aloud Intelligence.")
        return
    result = compare_reading(reference_text, transcript)
    c1, c2, c3 = st.columns(3)
    c1.metric("Transcript match", f'{result["accuracy"]}%')
    c2.metric("Matched words", f'{result["correct"]}/{result["reference_count"]}')
    c3.metric("Word differences", result["total_errors"])
    st.progress(result["accuracy"] / 100)
    if result["comparison"]:
        with st.expander("View word-by-word comparison", expanded=False):
            st.dataframe(pd.DataFrame(result["comparison"]), use_container_width=True, hide_index=True)
    a, b = st.columns(2)
    with a:
        st.markdown("**Potentially skipped words**")
        st.write(", ".join(result["skipped"]) if result["skipped"] else "None detected.")
        st.markdown("**Potential substitutions**")
        st.write(", ".join(f'{x["expected"]} → {x["recognised"]}' for x in result["substitutions"]) if result["substitutions"] else "None detected.")
    with b:
        st.markdown("**Additional recognised words**")
        st.write(", ".join(result["extra"]) if result["extra"] else "None detected.")
        st.markdown("**Consecutive repetitions**")
        st.write(", ".join(result["repeated"]) if result["repeated"] else "None detected.")
    st.caption("This compares the reference text with automatic speech recognition. Recognition mistakes can look like reading errors; it is not a pronunciation assessment.")


# =========================================================
# SESSION STATE AND STYLING
# =========================================================
DEFAULTS = {
    "logged_in": False, "username": "Guest", "language": "English",
    "practice_text": "", "weekly_goal": 5, "recording_version": 0,
    "last_analysis": None, "last_analysis_recording_id": None,
    "last_analysis_audio": None, "last_analysis_audio_key": None,
}
for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value
st.session_state.recording_history = load_recordings()

st.markdown("""
<style>
.main {background-color: #f7f9fc;}
h1, h2, h3 {color: #243b53;}
div.stButton > button {border-radius: 10px; font-weight: 600;}
</style>
""", unsafe_allow_html=True)


# =========================================================
# PAGES
# =========================================================
def welcome_page():
    st.title("🎙️ Articulate")
    st.subheader("Your personal speech practice companion")
    st.write("Practise speaking, understand your speaking patterns, and get actionable coaching.")
    st.divider()
    with st.form("login_form"):
        name = st.text_input("Enter your name", placeholder="Your name")
        language = st.selectbox("Choose your preferred language", ["English", "Hindi", "Telugu", "Tamil", "Kannada"])
        submitted = st.form_submit_button("Get Started", use_container_width=True)
    if submitted:
        if name.strip():
            st.session_state.username = name.strip()
            st.session_state.language = language
            st.session_state.logged_in = True
            st.rerun()
        else:
            st.error("Please enter your name.")


def dashboard_page():
    st.title("Welcome to Articulate 👋")
    st.write(f"Hello, **{st.session_state.username}**! Ready to practise?")
    history = st.session_state.recording_history
    count = len(history)
    average_wpm = round(sum(x["wpm"] for x in history) / count) if count else 0
    minutes = round(sum(x["duration"] for x in history) / 60, 1)
    a, b, c = st.columns(3)
    a.metric("Practice Sessions", count)
    b.metric("Average Speaking Pace", f"{average_wpm} WPM")
    c.metric("Practice Time", f"{minutes} min")
    st.divider()
    st.subheader("Your Weekly Goal")
    today = datetime.now().date()
    week_start = today - timedelta(days=today.weekday())
    weekly = []
    for item in history:
        try:
            d = datetime.strptime(item["date"], "%d %b %Y, %I:%M %p").date()
            if week_start <= d <= today:
                weekly.append(item)
        except (ValueError, TypeError, KeyError):
            pass
    goal = max(1, int(st.session_state.weekly_goal))
    completed = min(len(weekly), goal)
    st.progress(completed / goal)
    st.write(f"{completed} of {goal} practice sessions completed")
    st.caption("Scores and feedback are practice estimates, not a clinical assessment.")


def practice_page():
    st.title("🎤 Speech Practice")
    st.write("Record a short sample and receive personalised coaching.")
    mode = st.radio("Choose your practice mode:", ["📖 Read Aloud", "🗣️ Free Speaking"], horizontal=True, key="practice_mode")
    reference_text = ""
    if mode == "📖 Read Aloud":
        st.subheader("📖 Reading Practice")
        sample = ("Communication is an important skill in everyday life. "
                  "Speaking clearly helps us express our thoughts and ideas. "
                  "Regular practice can improve our fluency and confidence. "
                  "Every small step brings us closer to becoming better speakers.")
        if st.button("📚 Load Sample Passage"):
            st.session_state.practice_text_area = sample
        uploaded = st.file_uploader("Upload a text file (optional)", type=["txt"], key="practice_text_upload")
        if uploaded is not None:
            st.session_state.practice_text_area = uploaded.read().decode("utf-8", errors="replace")
        if "practice_text_area" not in st.session_state:
            st.session_state.practice_text_area = st.session_state.practice_text
        reference_text = st.text_area("Read the following passage aloud:", height=180, key="practice_text_area")
        st.session_state.practice_text = reference_text
    else:
        st.subheader("🗣️ Free Speaking Practice")
        st.write("Choose any topic and speak naturally for 30–60 seconds.")
        st.info("Suggested topic: Introduce yourself and describe one skill you want to improve.")

    st.divider()
    st.subheader("🎙️ Record Your Speech")
    audio_data = st.audio_input("Record your voice", key=f"speech_audio_{st.session_state.recording_version}")
    if audio_data is not None:
        audio_bytes = audio_data.getvalue()
        audio_key = str(uuid.uuid5(uuid.NAMESPACE_OID, str(len(audio_bytes)) + str(hash(audio_bytes))))
        if st.session_state.last_analysis_audio_key != audio_key:
            st.session_state.last_analysis = None
            st.session_state.last_analysis_recording_id = None
            st.session_state.last_analysis_audio = None
            st.session_state.last_analysis_audio_key = audio_key
        st.audio(audio_data)
        if st.button("🔍 Analyse My Speech", key="analyse_speech"):
            try:
                with st.spinner("Listening and analysing your speech..."):
                    analysis = transcribe_audio(audio_data)
                    analysis["practice_mode"] = mode
                    analysis["reference_text"] = reference_text
                    analysis["coach_report"] = build_coach_report(analysis)
                    st.session_state.last_analysis = analysis
                    st.session_state.last_analysis_audio = audio_bytes
                    st.session_state.last_analysis_recording_id = None
                st.success("Your speech coach report is ready!")
            except Exception as exc:
                st.error(f"Could not analyse audio: {exc}")

    analysis = st.session_state.last_analysis
    if analysis is None:
        st.info("Your transcript, speech insights and personal coaching plan will appear here after analysis.")
        return

    st.divider()
    st.subheader("📝 Your Speech Transcript")
    st.write(analysis["transcript"] or "No speech was recognised. Try recording again in a quiet environment.")
    a, b, c = st.columns(3)
    a.metric("Word Count", analysis["word_count"])
    b.metric("Overall Pace", f'{analysis["wpm"]} WPM')
    c.metric("Duration", f'{analysis["duration"]:.1f} sec')

    display_coach_report(analysis["coach_report"])
    display_fluency(analysis["coach_report"]["fluency"])
    if analysis["practice_mode"] == "📖 Read Aloud":
        display_reading_intelligence(analysis.get("reference_text", ""), analysis["transcript"])

    st.divider()
    st.subheader("💾 Save Your Practice")
    if st.session_state.last_analysis_recording_id is None:
        if st.button("💾 Save Recording and Coaching Report"):
            try:
                recording_id = save_recording({
                    "transcript": analysis["transcript"],
                    "word_count": analysis["word_count"],
                    "wpm": analysis["wpm"],
                    "duration": analysis["duration"],
                    "audio": st.session_state.last_analysis_audio,
                    "coach_report": analysis["coach_report"],
                    "practice_mode": analysis["practice_mode"],
                })
                st.session_state.last_analysis_recording_id = recording_id
                st.session_state.recording_history = load_recordings()
                st.success("Recording and coaching report saved!")
                st.rerun()
            except Exception as exc:
                st.error(f"Could not save recording: {exc}")
    else:
        st.success("This recording and its coaching report are saved in your history.")
    if st.button("🗑️ Discard Current Recording"):
        st.session_state.last_analysis = None
        st.session_state.last_analysis_recording_id = None
        st.session_state.last_analysis_audio = None
        st.session_state.last_analysis_audio_key = None
        st.session_state.recording_version += 1
        st.rerun()


def history_page():
    st.title("🗂️ Recording History")
    st.write("Listen to, download, review, or delete previous sessions.")
    history = st.session_state.recording_history
    if not history:
        st.info("No analysed recordings yet. Visit Practice to get started.")
        return
    st.write(f"**Total recordings: {len(history)}**")
    for recording in history:
        with st.container(border=True):
            st.subheader(f"🎙️ Practice session — {recording['date']}")
            a, b, c = st.columns(3)
            a.metric("Words", recording["word_count"])
            b.metric("Speaking Pace", f'{recording["wpm"]} WPM')
            c.metric("Duration", f'{recording["duration"]} sec')
            if recording.get("coach_score") is not None:
                st.metric("Personal Coach Score", f'{recording["coach_score"]:.0f}/100')
            if recording["audio"]:
                st.audio(recording["audio"], format="audio/wav")
            with st.expander("View transcript"):
                st.write(recording["transcript"] or "No words were recognised.")
            try:
                report = json.loads(recording.get("coach_json") or "{}")
            except (TypeError, json.JSONDecodeError):
                report = {}
            if report:
                with st.expander("View personal coaching report"):
                    display_coach_report(report)
            a, b = st.columns(2)
            with a:
                st.download_button("⬇️ Download Recording", data=recording["audio"] or b"",
                    file_name=f"articulate_{recording['id'][:8]}.wav", mime="audio/wav",
                    key=f"download_{recording['id']}", use_container_width=True)
            with b:
                if st.button("🗑️ Delete This Recording", key=f"delete_{recording['id']}", use_container_width=True):
                    delete_recording(recording["id"])
                    st.session_state.recording_history = load_recordings()
                    st.rerun()
    st.caption("Recordings are stored locally in articulate.db on this computer.")


def reports_page():
    st.title("📊 Speech Reports")
    history = st.session_state.recording_history
    if not history:
        st.info("Reports will appear after you save a recording.")
        return
    rows = []
    for item in history:
        rows.append({
            "Date": item["date"], "Words": item["word_count"],
            "Speaking pace (WPM)": item["wpm"],
            "Duration (seconds)": item["duration"],
            "Coach score": item.get("coach_score"),
        })
    df = pd.DataFrame(rows)
    st.dataframe(df, use_container_width=True, hide_index=True)
    st.subheader("Speaking Pace")
    chart = df.copy()
    chart["Session"] = range(len(chart), 0, -1)
    st.line_chart(chart.set_index("Session")["Speaking pace (WPM)"])
    scores = df.dropna(subset=["Coach score"])
    if not scores.empty:
        st.subheader("Personal Coach Score")
        scores = scores.copy()
        scores["Session"] = range(len(scores), 0, -1)
        st.line_chart(scores.set_index("Session")["Coach score"])


def get_progress_data():
    records = []
    for item in st.session_state.recording_history:
        try:
            date_value = datetime.strptime(item["date"], "%d %b %Y, %I:%M %p")
            records.append({
                "date": date_value, "wpm": item["wpm"],
                "duration": item["duration"], "words": item["word_count"],
                "coach_score": item.get("coach_score"),
            })
        except (ValueError, TypeError, KeyError):
            pass
    return sorted(records, key=lambda x: x["date"])


def progress_page():
    st.title("📈 Your Speech Progress")
    records = get_progress_data()
    if not records:
        st.info("Save your first practice session to see progress.")
        return
    total = len(records)
    minutes = round(sum(x["duration"] for x in records) / 60, 1)
    avg_wpm = round(sum(x["wpm"] for x in records) / total)
    a, b, c = st.columns(3)
    a.metric("Total Sessions", total)
    b.metric("Total Practice Time", f"{minutes} min")
    c.metric("Average Speaking Pace", f"{avg_wpm} WPM")
    st.divider()
    scored = [x for x in records if x["coach_score"] is not None]
    if scored:
        st.subheader("🧑‍🏫 Coaching Score Over Time")
        score_df = pd.DataFrame([{"Session": i + 1, "Score": x["coach_score"]} for i, x in enumerate(scored)])
        st.line_chart(score_df.set_index("Session"))
        if len(scored) >= 2:
            delta = scored[-1]["coach_score"] - scored[0]["coach_score"]
            st.metric("Change since first scored session", f"{delta:+.0f} points")
    st.subheader("🗣️ Speaking Pace Over Time")
    pace_df = pd.DataFrame([{"Session": i + 1, "WPM": x["wpm"]} for i, x in enumerate(records)])
    st.line_chart(pace_df.set_index("Session"))
    today = datetime.now().date()
    week_start = today - timedelta(days=today.weekday())
    weekly = [x for x in records if week_start <= x["date"].date() <= today]
    goal = max(1, int(st.session_state.weekly_goal))
    st.subheader("🎯 This Week's Goal")
    st.progress(min(len(weekly) / goal, 1.0))
    st.write(f"{len(weekly)} of {goal} sessions completed this week")
    st.caption("A higher coaching score is not automatically better speaking: compare the underlying metrics and your practice goal too.")


def goals_page():
    st.title("🎯 Weekly Goals")
    goal = st.number_input("Practice sessions per week", min_value=1, max_value=30,
                            value=int(st.session_state.weekly_goal), step=1)
    if st.button("Save Weekly Goal"):
        st.session_state.weekly_goal = int(goal)
        st.success("Your weekly goal has been updated!")
    today = datetime.now().date()
    week_start = today - timedelta(days=today.weekday())
    completed = 0
    for item in st.session_state.recording_history:
        try:
            d = datetime.strptime(item["date"], "%d %b %Y, %I:%M %p").date()
            if week_start <= d <= today:
                completed += 1
        except (ValueError, TypeError, KeyError):
            pass
    completed = min(completed, int(st.session_state.weekly_goal))
    st.progress(completed / int(st.session_state.weekly_goal))
    st.write(f"{completed}/{int(st.session_state.weekly_goal)} sessions completed this week")


# =========================================================
# NAVIGATION
# =========================================================
def main():
    if not st.session_state.logged_in:
        welcome_page()
        return
    with st.sidebar:
        st.markdown("# 🎙️ ARTICULATE")
        st.caption("Your personal speech coach")
        st.markdown("---")
        st.write(f"👤 {st.session_state.username}")
        st.caption(f"Language: {st.session_state.language}")
        if st.session_state.language != "English":
            st.caption("Speech recognition currently supports English only.")
        st.markdown("---")
        menu = st.radio("NAVIGATION", [
            "Dashboard", "Practice", "Recording History",
            "Reports", "Progress", "Weekly Goals"
        ], label_visibility="collapsed", key="main_navigation_radio")
        st.markdown("---")
        if st.button("Logout", use_container_width=True):
            st.session_state.logged_in = False
            st.session_state.last_analysis = None
            st.session_state.last_analysis_audio = None
            st.session_state.last_analysis_recording_id = None
            st.session_state.last_analysis_audio_key = None
            st.session_state.recording_version += 1
            st.rerun()
    if menu == "Dashboard":
        dashboard_page()
    elif menu == "Practice":
        practice_page()
    elif menu == "Recording History":
        history_page()
    elif menu == "Reports":
        reports_page()
    elif menu == "Progress":
        progress_page()
    elif menu == "Weekly Goals":
        goals_page()


if __name__ == "__main__":
    main()
