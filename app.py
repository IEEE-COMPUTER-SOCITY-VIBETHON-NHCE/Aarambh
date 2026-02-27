"""
╔══════════════════════════════════════════════════════════════╗
║         PitchCode — AI Mock Interview Simulator              ║
║         Hackathon MVP | Python + Streamlit + Gemini API      ║
╚══════════════════════════════════════════════════════════════╝

SETUP:
  pip install streamlit anthropic plotly
  export ANTHROPIC_API_KEY="your-key-here"
  streamlit run app.py

FOLDER STRUCTURE (single-file MVP):
  pitchcode/
  ├── app.py              ← You are here (entire app)
  ├── performance.txt     ← Auto-created for tracking attempts
  └── README.md           ← Optional

"""
import sqlite3
import streamlit as st
from groq import Groq
import json
import re
import os
import plotly.graph_objects as go
from datetime import datetime


# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="PitchCode",
    page_icon="🎯",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# ─────────────────────────────────────────────
# CUSTOM CSS — Clean dark tech aesthetic
# ─────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Inter:wght@300;400;500;600&display=swap');

  html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    background-color: #0d0f14;
    color: #e2e8f0;
  }
  h1, h2, h3 { font-family: 'Space Mono', monospace; }

  .stButton > button {
    background: linear-gradient(135deg, #6366f1, #8b5cf6);
    color: white;
    border: none;
    border-radius: 8px;
    padding: 0.6rem 1.8rem;
    font-weight: 600;
    font-size: 0.95rem;
    transition: all 0.2s;
    width: 100%;
  }
  .stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 25px rgba(99,102,241,0.4);
  }

  .card {
    background: #1a1d27;
    border: 1px solid #2d3148;
    border-radius: 12px;
    padding: 1.2rem 1.5rem;
    margin-bottom: 1rem;
  }
  .blind-spot-card {
    background: #1f1520;
    border-left: 4px solid #f43f5e;
    border-radius: 0 10px 10px 0;
    padding: 0.9rem 1.2rem;
    margin-bottom: 0.7rem;
  }
  .strength-card {
    background: #111f1a;
    border-left: 4px solid #10b981;
    border-radius: 0 10px 10px 0;
    padding: 0.9rem 1.2rem;
    margin-bottom: 0.7rem;
  }
  .hri-badge {
    text-align: center;
    background: linear-gradient(135deg, #1e1b4b, #312e81);
    border: 2px solid #6366f1;
    border-radius: 16px;
    padding: 2rem;
    margin: 1.5rem 0;
  }
  .hri-number {
    font-family: 'Space Mono', monospace;
    font-size: 4rem;
    font-weight: 700;
    color: #a5b4fc;
  }
  .scenario-card {
    background: #1a1d27;
    border: 1px solid #2d3148;
    border-radius: 10px;
    padding: 1.2rem;
    cursor: pointer;
    transition: border-color 0.2s;
    margin-bottom: 0.8rem;
  }
  .step-indicator {
    display: flex;
    gap: 0.5rem;
    margin-bottom: 1.5rem;
    justify-content: center;
  }
  .step-dot {
    width: 10px; height: 10px;
    border-radius: 50%;
    background: #2d3148;
    display: inline-block;
  }
  .step-dot.active { background: #6366f1; }
  .step-dot.done { background: #10b981; }
  .divider { border-top: 1px solid #2d3148; margin: 1.5rem 0; }
  .tag {
    display: inline-block;
    background: #1e2035;
    border: 1px solid #3d4266;
    border-radius: 20px;
    padding: 0.2rem 0.8rem;
    font-size: 0.78rem;
    color: #94a3b8;
    margin-right: 0.4rem;
  }
  .stTextArea textarea {
    background: #1a1d27 !important;
    border: 1px solid #2d3148 !important;
    color: #e2e8f0 !important;
    font-family: 'Space Mono', monospace !important;
    font-size: 0.85rem !important;
  }
  .stSelectbox > div > div {
    background: #1a1d27 !important;
    border: 1px solid #2d3148 !important;
    color: #e2e8f0 !important;
  }
  .stTextInput > div > div > input {
    background: #1a1d27 !important;
    border: 1px solid #2d3148 !important;
    color: #e2e8f0 !important;
  }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# SCENARIOS DATABASE
# Pre-written scenarios — no DB needed!
# ─────────────────────────────────────────────
SCENARIOS = {
    "AI & Machine Learning": [
        {
            "id": "ai_1",
            "title": "Spam Email Classifier",
            "tags": ["Classification", "NLP", "Python"],
            "problem": """**Context:** Your college's IT department receives 500+ emails daily. 
About 40% are spam. They want a Python-based spam classifier.

**Your Task:**
Write a Python function (or pseudocode) that:
1. Takes an email's subject + body as input
2. Classifies it as SPAM or NOT SPAM
3. Returns a confidence score (0–1)

**Constraints:**
- You may use any libraries (sklearn, nltk, etc.)
- Assume you have a labeled dataset available
- Handle edge cases: empty emails, mixed languages

**Expected Output:** A function signature, core logic, and brief comments explaining your approach.""",
        },
        {
            "id": "ai_2",
            "title": "Student Performance Predictor",
            "tags": ["Regression", "ML Pipeline", "Ethics"],
            "problem": """**Context:** A university wants to predict which students might fail 
their semester exams so advisors can intervene early.

**Your Task:**
Design a Python ML pipeline that:
1. Takes student data (attendance %, assignment scores, past GPA)
2. Predicts risk level: LOW / MEDIUM / HIGH
3. Outputs top 3 contributing factors for each prediction

**Constraints:**
- Consider fairness — avoid bias on gender/caste features
- Model should be explainable to non-technical advisors
- Should work with incomplete data (some fields missing)

**Expected Output:** Data preprocessing steps, model choice with justification, and the prediction function.""",
        },
        {
            "id": "ai_3",
            "title": "Image Caption Generator",
            "tags": ["Deep Learning", "CNN", "NLP"],
            "problem": """**Context:** An NGO wants to auto-caption images uploaded by field workers 
who document rural infrastructure (roads, schools, water tanks).

**Your Task:**
Sketch a Python solution that:
1. Accepts an image as input
2. Generates a 1–2 sentence descriptive caption
3. Flags images that appear to show damaged infrastructure

**Constraints:**
- Limited compute (no GPU in deployment)
- Workers have slow internet — model should be lightweight
- Captions must be in simple English

**Expected Output:** Architecture choice, preprocessing steps, and the inference function outline.""",
        },
    ],
    "Computer Science": [
        {
            "id": "cs_1",
            "title": "File Organizer Script",
            "tags": ["Python", "OS Module", "Automation"],
            "problem": """**Context:** A content creator's Downloads folder has 800+ files — 
PDFs, images, videos, code files — all jumbled together.

**Your Task:**
Write a Python script that:
1. Scans a given folder path
2. Automatically sorts files into subfolders by type (Images/, Videos/, Docs/, Code/)
3. Handles duplicates (don't overwrite — rename with _copy suffix)
4. Generates a summary report: how many files moved, any errors

**Constraints:**
- Must work on Windows and Linux paths
- Should NOT delete any files
- Handle permission errors gracefully

**Expected Output:** Complete script with functions for scanning, categorizing, moving, and reporting.""",
        },
        {
            "id": "cs_2",
            "title": "API Rate Limiter",
            "tags": ["Backend", "Algorithms", "System Design"],
            "problem": """**Context:** You're building a public API for a startup. 
Free users get 100 requests/hour. Premium users get 1000 requests/hour.

**Your Task:**
Implement a Python rate limiter class that:
1. Tracks requests per user (by API key)
2. Returns: ALLOWED or BLOCKED with retry-after time in seconds
3. Automatically resets counters every hour
4. Handles concurrent requests safely

**Constraints:**
- No external databases — use in-memory storage
- Must handle 10,000 users simultaneously
- Should be efficient: O(1) lookup time

**Expected Output:** RateLimiter class with track_request() and check_limit() methods, with time complexity noted.""",
        },
        {
            "id": "cs_3",
            "title": "Mini Search Engine",
            "tags": ["Data Structures", "Indexing", "Algorithms"],
            "problem": """**Context:** A college library has 5,000 book descriptions in a text file. 
Students want to search by keyword and get ranked results.

**Your Task:**
Build a Python search engine that:
1. Indexes all book descriptions from a text file on startup
2. Accepts a keyword query from the user
3. Returns top 5 matching books, ranked by relevance
4. Shows which sentence in the description matched

**Constraints:**
- Must return results in under 200ms for any query
- Should handle typos (fuzzy matching is a bonus)
- Case-insensitive search

**Expected Output:** Indexing function, search function with ranking logic, and the query interface.""",
        },
    ],
}


# ─────────────────────────────────────────────
# PROMPT TEMPLATES
# These are the core AI prompts — tune these for better results!
# ─────────────────────────────────────────────

def get_followup_prompt(scenario_title, code, pitch):
    """
    PROMPT 1: Generates 3 personalized follow-up interview questions.
    Key: Questions are based on the ACTUAL code/pitch, not generic ones.
    """
    return f"""You are a senior technical interviewer conducting a placement interview.

The candidate was given this problem: "{scenario_title}"

Their submitted code:
```
{code}
```

Their pitch (how they explained their solution):
"{pitch}"

Your task: Generate exactly 3 follow-up interview questions that are DEEPLY PERSONALIZED to what they actually wrote.

Rules for questions:
1. Question 1 — Probe a specific technical decision they made (or missed) in the code
2. Question 2 — Challenge their explanation logic (find a gap or assumption in the pitch)  
3. Question 3 — Ask about an edge case or failure scenario their code doesn't handle

Format your response as a JSON array ONLY, no extra text:
[
  "Question 1 text here",
  "Question 2 text here", 
  "Question 3 text here"
]"""


def get_evaluation_prompt(scenario_title, code, pitch, questions, answers):
    """
    PROMPT 2: The core blind spot evaluation.
    This is what makes PitchCode unique — psychologically intelligent analysis.
    """
    qa_text = "\n".join([f"Q{i+1}: {q}\nA{i+1}: {a}" for i, (q, a) in enumerate(zip(questions, answers))])
    
    return f"""You are an expert technical psychologist and hiring manager conducting a deep competency evaluation.

Problem given: "{scenario_title}"

=== CANDIDATE SUBMISSION ===
CODE:
{code}

PITCH:
{pitch}

=== FOLLOW-UP INTERVIEW ===
{qa_text}

=== YOUR TASK ===
Perform a HOLISTIC blind spot analysis. Look for PATTERNS across all three submissions:
- How they CODE reveals their technical depth
- How they PITCH reveals their communication architecture  
- How they ANSWER follow-ups reveals their defensive reasoning and confidence calibration

Identify cognitive patterns like:
- Surface-level understanding (buzzwords without depth)
- Overconfidence without justification (claims without evidence in code)
- Weak structuring (no logical flow in explanations)
- Edge case blindness (ignoring failure scenarios)
- Communication-logic mismatch (explains well but codes poorly, or vice versa)

Return ONLY a valid JSON object with these exact keys:
{{
  "technical_score": <integer 0-10>,
  "logical_reasoning_score": <integer 0-10>,
  "communication_score": <integer 0-10>,
  "confidence_score": <integer 0-10>,
  "blind_spots": [
    "<Specific blind spot 1 with evidence from their submission>",
    "<Specific blind spot 2 with evidence>",
    "<Specific blind spot 3 with evidence>"
  ],
  "strengths": [
    "<Genuine strength 1 observed>",
    "<Genuine strength 2 observed>"
  ],
  "improvement_plan": "<A 3-step structured roadmap, written like a mentor, not a robot. Reference their actual weak areas.>",
  "hiring_readiness_index": <integer 0-100>
}}

Be honest but constructive. Base every claim on actual evidence from their code/pitch/answers."""


# ─────────────────────────────────────────────
# API FUNCTIONS
# ─────────────────────────────────────────────






 
def call_ai(prompt, max_tokens=1000):
    client = Groq(api_key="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")
    
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": "You are a helpful assistant. Always respond with valid JSON only. No extra text, no markdown, no code blocks."},
            {"role": "user", "content": prompt}
        ],
        max_tokens=max_tokens,
        temperature=0.7,
        response_format={"type": "json_object"}  # 👈 forces clean JSON
    )
    
    return response.choices[0].message.content


def parse_json_response(raw_text):
    """
    Safely parse JSON from Claude's response.
    Claude sometimes wraps JSON in markdown — this handles that.
    """
    # Try direct parse first
    try:
        return json.loads(raw_text)
    except json.JSONDecodeError:
        pass
    
    # Try extracting JSON from markdown code blocks
    json_match = re.search(r'```(?:json)?\s*([\s\S]*?)\s*```', raw_text)
    if json_match:
        try:
            return json.loads(json_match.group(1))
        except json.JSONDecodeError:
            pass
    
    # Try finding raw JSON object in text
    json_match = re.search(r'\{[\s\S]*\}', raw_text)
    if json_match:
        try:
            return json.loads(json_match.group(0))
        except json.JSONDecodeError:
            pass
    
    # If all fails, return a default structure
    st.warning("Could not parse AI response. Using fallback scores.")
    return {
        "technical_score": 5,
        "logical_reasoning_score": 5,
        "communication_score": 5,
        "confidence_score": 5,
        "blind_spots": ["Could not parse evaluation. Please retry."],
        "strengths": ["Completed the assessment."],
        "improvement_plan": "Please retry the evaluation.",
        "hiring_readiness_index": 50
    }


# ─────────────────────────────────────────────
# LOCAL STORAGE — performance.txt
# Simple text file tracking (no DB needed!)
# ─────────────────────────────────────────────

def save_attempt(name, usn, department, scenario, scores):
    """Save attempt summary to performance.txt"""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    line = (f"{timestamp} | {name} | {usn} | {department} | "
            f"{scenario} | HRI:{scores.get('hiring_readiness_index', 0)}% | "
            f"Tech:{scores.get('technical_score', 0)} | "
            f"Logic:{scores.get('logical_reasoning_score', 0)} | "
            f"Comm:{scores.get('communication_score', 0)} | "
            f"Conf:{scores.get('confidence_score', 0)}\n")
    
    with open("performance.txt", "a") as f:
        f.write(line)

def init_db():
    conn = sqlite3.connect("pitchcode.db")
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS attempts (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp TEXT,
        name TEXT,
        usn TEXT,
        department TEXT,
        scenario TEXT,
        technical_score INTEGER,
        logical_score INTEGER,
        communication_score INTEGER,
        confidence_score INTEGER,
        hiring_readiness INTEGER
    )''')
    conn.commit()
    conn.close()

def save_to_db(name, usn, department, scenario, scores):
    conn = sqlite3.connect("pitchcode.db")
    c = conn.cursor()
    c.execute('''INSERT INTO attempts VALUES (
        NULL, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
    )''', (
        datetime.now().strftime("%Y-%m-%d %H:%M"),
        name, usn, department, scenario,
        scores.get("technical_score", 0),
        scores.get("logical_reasoning_score", 0),
        scores.get("communication_score", 0),
        scores.get("confidence_score", 0),
        scores.get("hiring_readiness_index", 0)
    ))
    conn.commit()
    conn.close()
# ─────────────────────────────────────────────
# CHART FUNCTIONS
# ─────────────────────────────────────────────

def render_score_chart(scores):
    """
    Renders a beautiful horizontal bar chart using Plotly.
    Dark theme, colored bars per score range.
    """
    categories = ["Technical", "Logical Reasoning", "Communication", "Confidence"]
    values = [
        scores.get("technical_score", 0),
        scores.get("logical_reasoning_score", 0),
        scores.get("communication_score", 0),
        scores.get("confidence_score", 0),
    ]
    
    # Color bars based on score (red → yellow → green)
    colors = []
    for v in values:
        if v <= 3: colors.append("#f43f5e")      # Red
        elif v <= 6: colors.append("#f59e0b")    # Amber
        else: colors.append("#10b981")            # Green
    
    fig = go.Figure(go.Bar(
        x=values,
        y=categories,
        orientation='h',
        marker=dict(color=colors, line=dict(color='rgba(0,0,0,0)', width=0)),
        text=[f"{v}/10" for v in values],
        textposition='outside',
        textfont=dict(color='#e2e8f0', size=13, family='Space Mono'),
    ))
    
    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(26,29,39,0.8)',
        xaxis=dict(
            range=[0, 12],
            showgrid=True,
            gridcolor='#2d3148',
            tickfont=dict(color='#64748b'),
            title=None,
        ),
        yaxis=dict(
            tickfont=dict(color='#e2e8f0', size=13),
            title=None,
        ),
        margin=dict(l=20, r=60, t=20, b=20),
        height=260,
        showlegend=False,
    )
    
    st.plotly_chart(fig, use_container_width=True)


# ─────────────────────────────────────────────
# NAVIGATION HELPER
# Streamlit has no built-in routing — we use session_state
# ─────────────────────────────────────────────

def goto(page):
    """Navigate to a different page."""
    st.session_state.page = page
    st.rerun()


def init_session():
    """Initialize all session state variables on first load."""
    defaults = {
        "page": "login",
        "name": "",
        "usn": "",
        "department": "",
        "selected_scenario": None,
        "code_submission": "",
        "pitch_submission": "",
        "followup_questions": [],
        "followup_answers": [],
        "evaluation": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def render_progress(current_step):
    """Show step progress dots at top of pages."""
    steps = ["login", "welcome", "scenario", "code", "pitch", "interview", "results"]
    step_idx = steps.index(current_step) if current_step in steps else 0
    
    dots = ""
    for i, s in enumerate(steps[1:], 0):  # Skip login
        if i < step_idx:
            dots += '<span class="step-dot done"></span>'
        elif i == step_idx - 1:
            dots += '<span class="step-dot active"></span>'
        else:
            dots += '<span class="step-dot"></span>'
    
    st.markdown(f'<div class="step-indicator">{dots}</div>', unsafe_allow_html=True)


# ─────────────────────────────────────────────
# PAGE RENDERERS
# Each page is a separate function — clean and modular!
# ─────────────────────────────────────────────

def page_login():
    """PAGE 1: Login — collect user info, no authentication."""
    st.markdown("""
    <div style="text-align:center; padding: 2rem 0 1rem">
      <h1 style="font-size:2.2rem; margin:0; color:#a5b4fc;">PitchCode</h1>
      <p style="color:#64748b; font-size:0.9rem; font-family:'Space Mono'; margin-top:0.3rem;">
        AI Mock Interview Simulator
      </p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("#### 👤 Tell us who you are")
    st.markdown('<p style="color:#64748b; font-size:0.85rem;">No account needed. Just your details.</p>', unsafe_allow_html=True)
    
    name = st.text_input("Full Name", placeholder="e.g. ram agarwal", key="input_name")
    usn = st.text_input("USN / Roll Number", placeholder="e.g. 1DA21CS042", key="input_usn")
    dept = st.selectbox("Department", ["", "AI & Machine Learning", "Computer Science"], key="input_dept")
    
    st.markdown('</div>', unsafe_allow_html=True)
    
    if st.button("🚀 Enter PitchCode"):
        if not name.strip():
            st.error("Please enter your name.")
        elif not usn.strip():
            st.error("Please enter your USN.")
        elif not dept:
            st.error("Please select your department.")
        else:
            # Save to session state
            st.session_state.name = name.strip()
            st.session_state.usn = usn.strip().upper()
            st.session_state.department = dept
            goto("welcome")
    
    st.markdown('<p style="text-align:center; color:#334155; font-size:0.75rem; margin-top:2rem;">Solve it. Pitch it. Defend it. 🎯</p>', unsafe_allow_html=True)


def page_welcome():
    """PAGE 2: Welcome screen with description and start button."""
    render_progress("welcome")
    
    st.markdown(f"""
    <div style="text-align:center; padding: 1rem 0 2rem">
      <p style="color:#6366f1; font-size:0.85rem; font-family:'Space Mono'; letter-spacing:0.1em;">WELCOME BACK</p>
      <h1 style="font-size:1.9rem; color:#e2e8f0; margin: 0.3rem 0;">
        Hey, {st.session_state.name.split()[0]} 👋
      </h1>
      <p style="color:#64748b; font-size:0.85rem;">{st.session_state.department} | {st.session_state.usn}</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("""
    <h2 style="color:#a5b4fc; font-size:1.2rem; margin-bottom:0.5rem;">
      PitchCode — AI Mock Interview Simulator
    </h2>
    <p style="color:#94a3b8; line-height:1.7;">
      Solve a real-world problem. Pitch your solution like a pro. 
      Defend your decisions under pressure. Then discover the cognitive 
      blind spots that could cost you the job offer.
    </p>
    <div style="margin-top:1.2rem;">
      <span class="tag">💻 Coding Round</span>
      <span class="tag">🎤 Pitch Round</span>
      <span class="tag">🔥 Live Q&A</span>
      <span class="tag">🧠 Blind Spot AI</span>
    </div>
    """, unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)
    
    # How it works
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("#### How It Works")
    cols = st.columns(4)
    steps_info = [
        ("💻", "Code", "Solve a real problem in your domain"),
        ("🎙️", "Pitch", "Explain your approach in 4–5 sentences"),
        ("🔥", "Defend", "Answer 3 personalized AI follow-ups"),
        ("🧠", "Discover", "See your blind spots & hiring score"),
    ]
    for col, (icon, title, desc) in zip(cols, steps_info):
        col.markdown(f"""
        <div style="text-align:center;">
          <div style="font-size:1.5rem;">{icon}</div>
          <div style="font-weight:600; color:#e2e8f0; font-size:0.85rem; margin:0.3rem 0;">{title}</div>
          <div style="color:#64748b; font-size:0.75rem;">{desc}</div>
        </div>
        """, unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)
    
    if st.button("🎯 Start PitchCode"):
        goto("scenario")


def page_scenario():
    """PAGE 3: Pick a scenario from your department's options."""
    render_progress("scenario")
    
    st.markdown("### 🗂️ Choose Your Scenario")
    st.markdown(f'<p style="color:#64748b;">Showing scenarios for <b style="color:#a5b4fc;">{st.session_state.department}</b></p>', unsafe_allow_html=True)
    
    dept_scenarios = SCENARIOS.get(st.session_state.department, [])
    
    selected_id = st.session_state.get("_selected_scenario_id", None)
    
    for sc in dept_scenarios:
        # Highlight if selected
        border_color = "#6366f1" if selected_id == sc["id"] else "#2d3148"
        bg_color = "#1e2040" if selected_id == sc["id"] else "#1a1d27"
        
        st.markdown(f"""
        <div style="background:{bg_color}; border:2px solid {border_color}; 
                    border-radius:10px; padding:1.2rem; margin-bottom:0.8rem;">
          <h4 style="color:#e2e8f0; margin:0 0 0.4rem;">{sc['title']}</h4>
          <div>{''.join(f'<span class="tag">{t}</span>' for t in sc['tags'])}</div>
        </div>
        """, unsafe_allow_html=True)
        
        if st.button(f"Select: {sc['title']}", key=f"sel_{sc['id']}"):
            st.session_state._selected_scenario_id = sc["id"]
            st.session_state.selected_scenario = sc
            st.rerun()
    
    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
    
    if st.session_state.selected_scenario:
        sc = st.session_state.selected_scenario
        st.success(f"✅ Selected: **{sc['title']}**")
        if st.button("▶️ Start Assessment"):
            goto("code")
    else:
        st.info("👆 Select a scenario to continue.")


def page_code():
    """PAGE 4: Coding round — user writes code, no compilation."""
    render_progress("code")
    sc = st.session_state.selected_scenario
    
    st.markdown("### 💻 Coding Round")
    st.markdown(f'<p style="color:#6366f1; font-family:\'Space Mono\'; font-size:0.85rem;">SCENARIO: {sc["title"]}</p>', unsafe_allow_html=True)
    
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown(sc["problem"])
    st.markdown('</div>', unsafe_allow_html=True)
    
    st.markdown("#### ✍️ Write your solution")
    st.markdown('<p style="color:#64748b; font-size:0.83rem;">Code will not be compiled — focus on logic, structure, and approach.</p>', unsafe_allow_html=True)
    
    code = st.text_area(
        "Your Code",
        value=st.session_state.code_submission,
        height=320,
        placeholder="# Start coding here...\n# Write your functions, classes, and logic\n# Comments are encouraged!",
        label_visibility="collapsed"
    )
    
    col1, col2 = st.columns([1, 1])
    with col1:
        if st.button("⬅️ Back"):
            goto("scenario")
    with col2:
        if st.button("Next: Pitch Round ➡️"):
            if len(code.strip()) < 30:
                st.error("Please write at least some code before continuing.")
            else:
                st.session_state.code_submission = code
                goto("pitch")


def page_pitch():
    """PAGE 5: Pitch round — explain the solution in plain English."""
    render_progress("pitch")
    sc = st.session_state.selected_scenario
    
    st.markdown("### 🎙️ Pitch Your Solution")
    st.markdown(f'<p style="color:#6366f1; font-family:\'Space Mono\'; font-size:0.85rem;">SCENARIO: {sc["title"]}</p>', unsafe_allow_html=True)
    
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("""
    <p style="color:#94a3b8; line-height:1.7;">
      🎯 <b style="color:#e2e8f0;">Your Prompt:</b> Explain your solution approach, the key decisions you made, 
      why you chose them, and any known limitations — in <b style="color:#a5b4fc;">4–5 sentences.</b>
    </p>
    <p style="color:#64748b; font-size:0.82rem;">
      Pretend you're explaining to your interviewer right after submitting the code.
      Clarity and structure matter more than length.
    </p>
    """, unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)
    
    pitch = st.text_area(
        "Your Pitch",
        value=st.session_state.pitch_submission,
        height=200,
        placeholder="Example: 'My approach was to first preprocess the input by... I chose X over Y because... A known limitation is...'",
        label_visibility="collapsed"
    )
    
    word_count = len(pitch.split()) if pitch.strip() else 0
    color = "#10b981" if 50 <= word_count <= 150 else "#f59e0b"
    st.markdown(f'<p style="color:{color}; font-size:0.8rem;">Word count: {word_count} (aim for 50–150 words)</p>', unsafe_allow_html=True)
    
    col1, col2 = st.columns([1, 1])
    with col1:
        if st.button("⬅️ Back"):
            goto("code")
    with col2:
        if st.button("Next: AI Interview ➡️"):
            if len(pitch.strip()) < 30:
                st.error("Please write your pitch before continuing.")
            else:
                st.session_state.pitch_submission = pitch
                goto("interview")


def page_interview():
    """PAGE 6: AI generates 3 follow-up questions, user answers them."""
    render_progress("interview")
    sc = st.session_state.selected_scenario
    
    st.markdown("### 🔥 AI Mock Interview")
    st.markdown('<p style="color:#64748b;">The AI has read your code and pitch. Now it wants to dig deeper.</p>', unsafe_allow_html=True)
    
    # Generate questions only once (API CALL 1)
    if not st.session_state.followup_questions:
        with st.spinner("🤖 Interviewer is analyzing your submission..."):
            prompt = get_followup_prompt(
                sc["title"],
                st.session_state.code_submission,
                st.session_state.pitch_submission
            )
            try:
                raw = call_ai(prompt, max_tokens=600)
                # Parse JSON array of questions
                questions = json.loads(raw) if raw.strip().startswith("[") else parse_json_response(raw)
                if not isinstance(questions, list):
                    questions = ["What was your main technical challenge?",
                                "How would you handle edge cases?",
                                "How would you improve this in production?"]
                st.session_state.followup_questions = questions[:3]
                # Initialize empty answers
                st.session_state.followup_answers = ["", "", ""]
            except Exception as e:
                st.error(f"API Error: {e}")
                st.stop()
    
    questions = st.session_state.followup_questions
    
    for i, q in enumerate(questions):
        st.markdown(f"""
        <div class="card">
          <p style="color:#6366f1; font-size:0.78rem; font-family:'Space Mono'; margin-bottom:0.4rem;">
            QUESTION {i+1} of 3
          </p>
          <p style="color:#e2e8f0; font-size:1rem; font-weight:500; margin:0;">{q}</p>
        </div>
        """, unsafe_allow_html=True)
        
        answer = st.text_area(
            f"Your Answer {i+1}",
            value=st.session_state.followup_answers[i],
            height=120,
            placeholder="Be specific. Reference your code. Show you understand the trade-offs.",
            key=f"ans_{i}",
            label_visibility="collapsed"
        )
        st.session_state.followup_answers[i] = answer
    
    col1, col2 = st.columns([1, 1])
    with col1:
        if st.button("⬅️ Back to Pitch"):
            # Clear questions so they regenerate
            st.session_state.followup_questions = []
            goto("pitch")
    with col2:
        if st.button("🧠 Get My Evaluation"):
            answers = st.session_state.followup_answers
            if any(len(a.strip()) < 10 for a in answers):
                st.error("Please answer all 3 questions before continuing.")
            else:
                goto("results")


def page_results():
    """PAGE 7: Final dashboard with scores, blind spots, and improvement plan."""
    sc = st.session_state.selected_scenario
    
    # Run evaluation only once (API CALL 2)
    if not st.session_state.evaluation:
        with st.spinner("🧠 Analyzing your blind spots... This is the deep part."):
            prompt = get_evaluation_prompt(
                sc["title"],
                st.session_state.code_submission,
                st.session_state.pitch_submission,
                st.session_state.followup_questions,
                st.session_state.followup_answers
            )
            try:
                raw = call_ai(prompt, max_tokens=1200)
                evaluation = parse_json_response(raw)
                st.session_state.evaluation = evaluation
                
                # Save to local file
                save_attempt(
                    st.session_state.name,
                    st.session_state.usn,
                    st.session_state.department,
                    sc["title"],
                    evaluation
                )
                save_to_db(
                    st.session_state.name,
                    st.session_state.usn,
                    st.session_state.department,
                    sc["title"],
                    evaluation
                )
            except Exception as e:
                st.error(f"Evaluation error: {e}")
                st.stop()
    
    ev = st.session_state.evaluation
    hri = ev.get("hiring_readiness_index", 0)
    
    # Header
    st.markdown(f"""
    <div style="text-align:center; padding: 0.5rem 0 1.5rem">
      <p style="color:#6366f1; font-size:0.8rem; font-family:'Space Mono'; letter-spacing:0.1em;">EVALUATION COMPLETE</p>
      <h1 style="font-size:1.8rem; color:#e2e8f0; margin:0.3rem 0;">Your Blind Spot Report</h1>
      <p style="color:#64748b;">{st.session_state.name} · {sc["title"]}</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Hiring Readiness Index — the star metric
    hri_color = "#10b981" if hri >= 70 else "#f59e0b" if hri >= 50 else "#f43f5e"
    hri_label = "Interview Ready" if hri >= 70 else "Needs Work" if hri >= 50 else "Early Stage"
    
    st.markdown(f"""
    <div class="hri-badge">
      <p style="color:#64748b; font-size:0.85rem; margin:0 0 0.3rem; font-family:'Space Mono';">
        HIRING READINESS INDEX
      </p>
      <div class="hri-number" style="color:{hri_color};">{hri}%</div>
      <p style="color:{hri_color}; font-weight:600; margin:0.3rem 0 0;">{hri_label}</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Score Chart
    st.markdown("#### 📊 Skill Breakdown")
    render_score_chart(ev)
    
    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
    
    # Blind Spots
    st.markdown("#### 🔴 Blind Spots Detected")
    st.markdown('<p style="color:#64748b; font-size:0.83rem;">Areas where your understanding showed gaps — based on patterns across your code, pitch, and answers.</p>', unsafe_allow_html=True)
    
    for bs in ev.get("blind_spots", []):
        st.markdown(f'<div class="blind-spot-card"><p style="margin:0; color:#fca5a5;">{bs}</p></div>', unsafe_allow_html=True)
    
    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
    
    # Strengths
    st.markdown("#### 🟢 Strengths Observed")
    for s in ev.get("strengths", []):
        st.markdown(f'<div class="strength-card"><p style="margin:0; color:#6ee7b7;">{s}</p></div>', unsafe_allow_html=True)
    
    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
    
    # Improvement Plan
    st.markdown("#### 🗺️ Your Improvement Roadmap")
    st.markdown(f"""
    <div class="card">
      <p style="color:#94a3b8; line-height:1.8; margin:0;">{ev.get('improvement_plan', '')}</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
    
    # Actions
    col1, col2 = st.columns([1, 1])
    with col1:
        if st.button("🔄 Try Another Scenario"):
            # Reset everything except user info
            st.session_state.selected_scenario = None
            st.session_state._selected_scenario_id = None
            st.session_state.code_submission = ""
            st.session_state.pitch_submission = ""
            st.session_state.followup_questions = []
            st.session_state.followup_answers = []
            st.session_state.evaluation = None
            goto("scenario")
    with col2:
        if st.button("🏠 Start Fresh"):
            for key in list(st.session_state.keys()):
                del st.session_state[key]
            goto("login")
    
    # Closing line
    st.markdown("""
    <div style="text-align:center; margin-top:2.5rem; padding-top:1.5rem; border-top:1px solid #1e2035;">
      <p style="color:#334155; font-style:italic; font-size:0.9rem;">
        "The best interviewees aren't those who know everything —<br>they're those who know exactly what they don't know."
      </p>
      <p style="color:#4338ca; font-family:'Space Mono'; font-size:1rem; margin-top:0.5rem;">
        Come back stronger. 💪
      </p>
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────
# MAIN APP ROUTER
# Routes between pages using session_state.page
# ─────────────────────────────────────────────

def main():
    init_session()
    init_db()  # 👈 add this line at the top of main
    init_session()
    page = st.session_state.page
    
    if page == "login":
        page_login()
    elif page == "welcome":
        page_welcome()
    elif page == "scenario":
        page_scenario()
    elif page == "code":
        page_code()
    elif page == "pitch":
        page_pitch()
    elif page == "interview":
        page_interview()
    elif page == "results":
        page_results()
    else:
        goto("login")


if __name__ == "__main__":
    main()
