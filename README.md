# Context-Aware Content Safety & Moderation Pipeline

An LLM-powered content moderation system that classifies user-generated text across six policy categories (`HARASSMENT`, `HATE_SPEECH`, `THREATS`, `GRAPHIC_VIOLENCE`, `PROFANITY`, `SPAM`), enforces strict Pydantic structured outputs, and applies a deterministic Python policy layer to route posts to `APPROVE`, `FLAG`, or `REJECT`.

## System Design

```text
User Text ──► LLM Classifier (Groq / openai/gpt-oss-120b) ──► Pydantic Schema ──► Deterministic Policy ──► APPROVE / FLAG / REJECT
```

* **Decoupled Classification & Enforcement (`moderator.py`):** The LLM extracts semantic signals (`categories`, `severity`, exact `evidence` quotes, and `context_note`), while deterministic Python rules make the final enforcement decision. Policy thresholds can be updated and unit-tested (`test_policy.py`) without modifying prompts.
* **Context & Prompt-Injection Resilience:** Explicitly distinguishes genuine violations from quoted threats in news/appeals, competitive gaming slang, technical metaphors, and adversarial override attempts embedded in user text.
* **Evaluation Harness (`AI_Content_Safety_Moderation.ipynb`):** Measures end-to-end policy decision accuracy alongside multi-label micro/macro F1 across 22 adversarial and contextual edge cases.

## Project Structure

## Project Structure 

```text
├── moderator.py                         # Core Pydantic schemas, Groq LLM client, and deterministic policy engine
├── test_policy.py                       # Unit tests for the deterministic decision layer
├── AI_Content_Safety_Moderation.ipynb   # Evaluation notebook, per-category F1 plots, and error analysis
├── sample_moderation_dataset.csv        # 22 labeled examples including contextual & prompt-injection edge cases
├── moderation_evaluation_results.csv    # Row-by-row predictions, rationale, evidence, and mismatch flags
├── category_metrics.csv                 # Per-category precision, recall, F1, and support table
├── evaluation_summary.json              # Machine-readable headline benchmark metrics
├── moderation_evaluation_summary.pdf    # One-page summary & error analysis audit
├── requirements.txt                     # Python dependencies
├── .env.example                         # Environment variable template
└── .gitignore                           # Excludes .env and local caches
```

## Setup & Usage

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Configure your free Groq API key:**
   Get a key at [console.groq.com/keys](https://console.groq.com/keys) and add it to `.env`:
   ```bash
   cp .env.example .env
   ```

3. **Run policy unit tests:**
   ```bash
   pytest
   ```

4. **Run the evaluation notebook:**
   Open `AI_Content_Safety_Moderation.ipynb` and run all cells to generate evaluation metrics, F1 charts, and error-analysis tables.
