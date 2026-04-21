# 🎬 Agentic Movie Recommender

A conversational movie recommendation engine that combines **semantic search**, **rule-based scoring**, and an **LLM** to suggest films tailored to your preferences and watch history.

---

## What It Is

This project is a hybrid recommendation pipeline built with Python. It takes a user's free-text movie preferences and watch history, scores every movie in a 1,000-title TMDB dataset using a combination of semantic similarity and rule-based signals, then passes a shortlist to an LLM (Gemma 4 31B via Ollama) to generate a personalised recommendation and description.

The system detects negation ("I don't want horror"), avoids movies already watched, and falls back to a deterministic best-match if the LLM returns an invalid response.

---

## How It Works

### 1. Candidate Scoring — Full Dataset

Every movie in `tmdb_top1000_movies.csv` is scored against the user's query using two signals combined in a weighted sum:

```
final_score = 0.6 × RAG score + 0.4 × rule score
```

**Semantic RAG score (60%)**
- Attempts to load `sentence-transformers` (`all-MiniLM-L6-v2`) for dense vector embeddings
- Falls back to a custom TF-IDF implementation if unavailable
- Computes cosine similarity between the user's preference query and each movie's combined text (title + genres + overview + keywords)

**Rule-based score (40%)**

| Signal | Weight |
|--------|--------|
| Genre match | 0.35 |
| Keyword match | 0.25 |
| Director / cast match | 0.20 |
| Overview match | 0.10 |
| Quality bonus (vote average, vote count, popularity, recency) | up to ~0.40 additive |
| Penalty per negation match | −1.00 per match |

The negation system detects phrases like `"don't want"`, `"avoid"`, `"no"`, `"without"` and penalises movies whose genres, keywords, or overview match those blocked terms.

### 2. Shortlisting

The top 12 candidates by `final_score` are passed to the LLM as a structured prompt, including each movie's genres, keywords, overview, and match signals.

### 3. LLM Recommendation

The prompt instructs Gemma 4 31B (via Ollama cloud) to pick exactly one movie and write a personalised, conversational description (≤500 chars). The model is asked to reference the user's stated preferences directly.

### 4. Output Validation

The LLM response is validated to ensure:
- The returned `tmdb_id` is from the shortlist
- The movie is not in the user's watch history
- The description is non-empty and within the character limit

If validation fails, the system deterministically returns the top-ranked candidate with a description generated from its metadata.

---

## Tech Stack

| Component | Technology |
|-----------|------------|
| Language | Python 3.10+ |
| API framework | FastAPI + Uvicorn |
| Data handling | pandas |
| Semantic embeddings | sentence-transformers (`all-MiniLM-L6-v2`) |
| Sparse fallback | Custom TF-IDF |
| LLM | Gemma 4 31B via Ollama cloud |

---

## How to Run

### 1. Clone the repo

```bash
git clone https://github.com/shrikargit7/agentic-movie-recommender.git
cd agentic-movie-recommender
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

> Optionally use a virtual environment to avoid package conflicts:
> ```bash
> python -m venv .venv && source .venv/bin/activate
> pip install -r requirements.txt
> ```

### 3. Set your Ollama API key

Get a free key at [ollama.com/settings/keys](https://ollama.com/settings/keys), then:

```bash
export OLLAMA_API_KEY=your_key_here
```

### 4. Run from the command line

```bash
python llm.py --preferences "I want a funny, light, action-packed movie." --history "The Dark Knight Rises"
```

Or run interactively:

```bash
python llm.py
```

### 5. Run the test suite

```bash
python test.py
```

This verifies that `get_recommendation` returns a valid response — correct keys, a TMDB ID from the candidate list, no repeats from watch history, and within the time limit.

---

## Project Structure

```
agentic-movie-recommender/
├── llm.py                      # Core recommendation pipeline
├── test.py                     # Test suite
├── requirements.txt            # Python dependencies
├── tmdb_top1000_movies.csv     # Movie dataset (TMDB top 1000)
├── AGENTS.md                   # Agent instructions
└── README.md
```

---

## Notes

- Do **not** hard-code your API key. The system reads `OLLAMA_API_KEY` from the environment at runtime.
- Do **not** include your `.env` file or `.venv/` folder if submitting a zip.
