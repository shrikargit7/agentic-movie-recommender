# 🎬 Agentic Movie Recommender

A conversational movie recommendation system that combines semantic search with a large language model (LLM) to suggest films tailored to your preferences and watch history.

---

## What It Is

This project is a hybrid **RAG (Retrieval-Augmented Generation)** pipeline built with FastAPI. It takes a user's free-text movie preferences and watch history, retrieves a shortlist of relevant candidates from a dataset of 1,000 top-rated TMDB movies, and passes them to an LLM (Gemma 4 31B via Ollama) to generate a personalised recommendation with a compelling description.

The system avoids recommending movies the user has already seen and returns a structured JSON response containing the TMDB ID and a custom blurb explaining why the movie is a good fit.

---

## How It Works

1. **Candidate Retrieval** — The top movies are filtered from `tmdb_top1000_movies.csv` by vote count. Movie metadata (title, year, genres, overview) is assembled into a prompt context.
2. **Prompt Construction** — User preferences and watch history are injected into a structured prompt that instructs the LLM to pick exactly one movie from the candidate list.
3. **LLM Call** — The prompt is sent to `gemma4:32b-cloud` via the [Ollama](https://ollama.com) API using your `OLLAMA_API_KEY`.
4. **Structured Output** — The LLM responds with a JSON object containing:
   - `tmdbid` — the TMDB ID of the recommended movie
   - `description` — a personalised blurb (≤500 chars) explaining why it matches

---

## Tech Stack

| Component | Technology |
|-----------|------------|
| API framework | FastAPI + Uvicorn |
| Data handling | pandas |
| LLM | Gemma 4 31B via Ollama cloud |
| Embeddings (optional) | sentence-transformers |
| Language | Python 3.10+ |

---

## How to Run

### 1. Clone the repo

```bash
git clone https://github.com/shrikargit7/agentic-movie-recommender.git
cd agentic-movie-recommender
```

### 2. Set up a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate        # macOS/Linux
# .venv\Scripts\activate         # Windows
pip install -r requirements.txt
```

### 3. Set your Ollama API key

Get a free key at [ollama.com/settings/keys](https://ollama.com/settings/keys), then:

```bash
export OLLAMA_API_KEY=your_key_here
```

### 4. Run from the command line

```bash
python llm.py --preferences "I want a funny, light, action-packed movie." --history "The Dark Knight Rises"
```

Or run interactively (omit the flags and you'll be prompted):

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
├── llm.py                      # Core recommendation logic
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
