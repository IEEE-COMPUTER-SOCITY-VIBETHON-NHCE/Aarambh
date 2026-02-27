# 🎯 PitchCode — AI Mock Interview Simulator

> Solve it. Pitch it. Defend it. Discover your blind spots.

## Quick Start (2 minutes)

```bash
# 1. Install dependencies
pip install streamlit anthropic plotly

# 2. Set your Claude API key
export ANTHROPIC_API_KEY="your-key-here"

# OR create .streamlit/secrets.toml:
# ANTHROPIC_API_KEY = "your-key-here"

# 3. Run the app
streamlit run app.py
```

---

## Project Structure

```
pitchcode/
├── app.py              ← Entire app (single file MVP)
├── performance.txt     ← Auto-created on first use
└── README.md
```

---

## App Flow

```
Login → Welcome → Scenario Picker → Coding Round →
Pitch Round → AI Interview (API Call 1) →
Blind Spot Evaluation (API Call 2) → Dashboard
```

## Two API Calls Only

| Call | When | What |
|------|------|------|
| Call 1 | After pitch submitted | Generates 3 personalized follow-up Q's |
| Call 2 | After follow-ups answered | Full blind spot evaluation → JSON |

---

## Key Files to Edit

- **Scenarios**: Edit the `SCENARIOS` dict in `app.py` (~line 60)
- **Prompts**: Edit `get_followup_prompt()` and `get_evaluation_prompt()` functions
- **Colors/Styling**: Edit the CSS block at the top of `app.py`
- **Model**: Change `claude-opus-4-5` to `claude-sonnet-4-5` for faster/cheaper responses

---

## Troubleshooting

| Problem | Fix |
|---------|-----|
| API key error | Set `ANTHROPIC_API_KEY` env variable |
| JSON parse error | Claude response malformed — prompts auto-fallback |
| Blank page | Check `streamlit run app.py` terminal for errors |
| Slow response | Switch to `claude-haiku-4-5-20251001` for speed |

---

*Built for hackathon. Powered by Anthropic Claude.*
