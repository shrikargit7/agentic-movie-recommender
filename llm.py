"""
Hybrid movie recommendation pipeline.

This module keeps the required Ollama client configuration and model, but
improves recommendation quality with:
1. full-dataset candidate retrieval
2. semantic-style RAG scoring
3. rule-based re-ranking
4. strict output validation with a deterministic fallback
"""

import argparse
import importlib
import json
import math
import os
import re
import time
from collections import Counter

import ollama
import pandas as pd

MODEL = "gemma4:31b-cloud"

DATA_PATH = os.path.join(os.path.dirname(__file__), "tmdb_top1000_movies.csv")
TOP_MOVIES = pd.read_csv(DATA_PATH).fillna("")

MAX_DESCRIPTION_CHARS = 500
MAX_SHORTLIST = 12
REQUEST_BUDGET_SECONDS = 19.0
LLM_TIMEOUT_SECONDS = 17.0
MIN_TOKEN_LENGTH = 2

STOPWORDS = {
    "a",
    "about",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "because",
    "but",
    "by",
    "for",
    "from",
    "fun",
    "good",
    "i",
    "if",
    "in",
    "into",
    "is",
    "it",
    "its",
    "me",
    "movie",
    "movies",
    "my",
    "of",
    "on",
    "or",
    "really",
    "show",
    "something",
    "that",
    "the",
    "their",
    "them",
    "to",
    "want",
    "watch",
    "with",
}

NEGATION_IGNORE_WORDS = STOPWORDS | {
    "all",
    "also",
    "any",
    "anything",
    "bit",
    "film",
    "films",
    "just",
    "kind",
    "kinds",
    "less",
    "little",
    "more",
    "one",
    "ones",
    "sort",
    "sorts",
    "stuff",
    "thing",
    "things",
    "too",
    "type",
    "types",
    "very",
}

NEGATION_TRIGGER_PATTERN = re.compile(
    r"\b(?:don't want|do not want|without|avoid|no|not)\b"
)
NEGATION_BOUNDARY_PATTERN = re.compile(
    r"[.!?;:]|\b(?:but|except|however|instead|though|although|yet)\b"
)

PREFERENCE_HINTS = {
    "funny": {"funny", "comedy", "humor", "humorous", "laugh"},
    "comedy": {"funny", "comedy", "humor", "humorous", "laugh"},
    "feel": {"heartwarming", "uplifting", "feel-good"},
    "feelgood": {"heartwarming", "uplifting", "feel-good"},
    "feel-good": {"heartwarming", "uplifting", "feel-good"},
    "action": {"action", "adventure", "thriller"},
    "superhero": {"superhero", "hero", "comic", "vigilante"},
    "romantic": {"romance", "romantic", "love"},
    "romance": {"romance", "romantic", "love"},
    "scary": {"horror", "scary", "fear", "creepy"},
    "family": {"family", "kids", "animated", "animation"},
    "thrilling": {"thriller", "suspense", "tense"},
}


def _safe_string(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and pd.isna(value):
        return ""
    return str(value)


def _normalize_space(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _normalize_key(text: str) -> str:
    lowered = _safe_string(text).lower()
    return re.sub(r"[^a-z0-9]+", "", lowered)


def _tokenize(text: str) -> list[str]:
    lowered = _safe_string(text).lower().replace("&", " and ")
    tokens = re.findall(r"[a-z0-9']+", lowered)
    cleaned = []
    for token in tokens:
        if token.endswith("'s"):
            token = token[:-2]
        token = token.strip("'")
        if len(token) < MIN_TOKEN_LENGTH:
            continue
        if token in STOPWORDS:
            continue
        cleaned.append(token)
    return cleaned


def _unique_in_order(words: list[str]) -> list[str]:
    seen = set()
    unique_words = []
    for word in words:
        if word in seen:
            continue
        seen.add(word)
        unique_words.append(word)
    return unique_words


def _extract_penalty_words(text: str) -> list[str]:
    lowered = _normalize_space(_safe_string(text).lower())
    if not lowered:
        return []

    trigger_matches = list(NEGATION_TRIGGER_PATTERN.finditer(lowered))
    penalty_words = []
    for index, trigger_match in enumerate(trigger_matches):
        next_trigger_start = (
            trigger_matches[index + 1].start()
            if index + 1 < len(trigger_matches)
            else len(lowered)
        )
        segment = lowered[trigger_match.end() : next_trigger_start]
        boundary_match = NEGATION_BOUNDARY_PATTERN.search(segment)
        if boundary_match:
            segment = segment[: boundary_match.start()]

        for token in re.findall(r"[a-z0-9']+", segment):
            if token.endswith("'s"):
                token = token[:-2]
            token = token.strip("'")
            if len(token) < MIN_TOKEN_LENGTH:
                continue
            if token in NEGATION_IGNORE_WORDS:
                continue
            penalty_words.append(token)

    return _unique_in_order(penalty_words)


def _augmented_preference_tokens(
    text: str,
    penalty_words: list[str] | None = None,
) -> set[str]:
    blocked_tokens = set(penalty_words or [])
    tokens = {token for token in _tokenize(text) if token not in blocked_tokens}
    expanded = set(tokens)
    compact_text = _normalize_space(_safe_string(text).lower().replace("_", ""))
    if "feel good" in compact_text and "feel-good" not in blocked_tokens:
        expanded.update({"feel-good", "heartwarming", "uplifting"})
    for token in list(tokens):
        expanded.update(PREFERENCE_HINTS.get(token, set()))
    expanded -= blocked_tokens
    return expanded


def _clip_text(text: str, limit: int) -> str:
    compact = _normalize_space(_safe_string(text))
    if len(compact) <= limit:
        return compact
    if limit <= 3:
        return compact[:limit]
    return compact[: limit - 3].rstrip() + "..."


def _build_embedding_text(row: pd.Series) -> str:
    parts = [
        _safe_string(row.get("title")),
        _safe_string(row.get("genres")),
        _safe_string(row.get("overview")),
        _safe_string(row.get("keywords")),
    ]
    return " | ".join(part for part in parts if part)


def _cosine_dense(left: list[float], right: list[float]) -> float:
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    dot = sum(a * b for a, b in zip(left, right))
    return dot / (left_norm * right_norm)


def _cosine_sparse(left: dict[str, float], right: dict[str, float]) -> float:
    if not left or not right:
        return 0.0
    left_norm = math.sqrt(sum(value * value for value in left.values()))
    right_norm = math.sqrt(sum(value * value for value in right.values()))
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    if len(left) > len(right):
        left, right = right, left
    dot = sum(value * right.get(token, 0.0) for token, value in left.items())
    return dot / (left_norm * right_norm)


def _try_sentence_transformer_backend(movie_texts: list[str]):
    try:
        sentence_transformers = importlib.import_module("sentence_transformers")
        SentenceTransformer = getattr(sentence_transformers, "SentenceTransformer")
        model = SentenceTransformer("all-MiniLM-L6-v2")
        embeddings = model.encode(
            movie_texts,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        dense_embeddings = [list(vector) for vector in embeddings]
        return {
            "name": "sentence-transformers",
            "kind": "dense",
            "model": model,
            "movie_embeddings": dense_embeddings,
        }
    except Exception:
        return None


def _build_tfidf_backend(movie_texts: list[str]):
    movie_token_counts = []
    document_frequency = Counter()
    for text in movie_texts:
        counts = Counter(_tokenize(text))
        movie_token_counts.append(counts)
        for token in counts:
            document_frequency[token] += 1

    total_docs = max(1, len(movie_texts))
    idf = {
        token: math.log((1 + total_docs) / (1 + freq)) + 1.0
        for token, freq in document_frequency.items()
    }

    movie_embeddings = []
    for counts in movie_token_counts:
        total_terms = sum(counts.values()) or 1
        movie_embeddings.append(
            {
                token: (count / total_terms) * idf[token]
                for token, count in counts.items()
            }
        )

    return {
        "name": "tfidf-fallback",
        "kind": "sparse",
        "idf": idf,
        "movie_embeddings": movie_embeddings,
    }


def _build_embedding_backend(movie_texts: list[str]):
    backend = _try_sentence_transformer_backend(movie_texts)
    if backend is not None:
        return backend
    return _build_tfidf_backend(movie_texts)


def _embed_query(text: str):
    if EMBEDDING_BACKEND["kind"] == "dense":
        vector = EMBEDDING_BACKEND["model"].encode(
            [_safe_string(text)],
            normalize_embeddings=True,
            show_progress_bar=False,
        )[0]
        return list(vector)

    counts = Counter(_tokenize(text))
    total_terms = sum(counts.values()) or 1
    idf = EMBEDDING_BACKEND["idf"]
    return {
        token: (count / total_terms) * idf.get(token, 0.0)
        for token, count in counts.items()
        if token in idf
    }


def _semantic_score(query_embedding, movie_embedding) -> float:
    if EMBEDDING_BACKEND["kind"] == "dense":
        cosine = _cosine_dense(query_embedding, movie_embedding)
    else:
        cosine = _cosine_sparse(query_embedding, movie_embedding)
    return max(0.0, min(1.0, (cosine + 1.0) / 2.0))


MOVIE_RECORDS = TOP_MOVIES.to_dict(orient="records")
MOVIE_TEXTS = [_build_embedding_text(row) for row in MOVIE_RECORDS]
EMBEDDING_BACKEND = _build_embedding_backend(MOVIE_TEXTS)

MAX_POPULARITY = max(float(value) for value in TOP_MOVIES["popularity"])
MAX_VOTE_COUNT = max(int(value) for value in TOP_MOVIES["vote_count"])
MIN_YEAR = min(int(value) for value in TOP_MOVIES["year"])
MAX_YEAR = max(int(value) for value in TOP_MOVIES["year"])

MOVIE_FEATURES = []
for index, row in enumerate(MOVIE_RECORDS):
    genres = _safe_string(row.get("genres"))
    keywords = _safe_string(row.get("keywords"))
    overview = _safe_string(row.get("overview"))
    title = _safe_string(row.get("title"))
    director = _safe_string(row.get("director"))
    top_cast = _safe_string(row.get("top_cast"))
    MOVIE_FEATURES.append(
        {
            "row": row,
            "embedding": EMBEDDING_BACKEND["movie_embeddings"][index],
            "title_key": _normalize_key(title),
            "title_tokens": set(_tokenize(title)),
            "genres_tokens": set(_tokenize(genres)),
            "keywords_tokens": set(_tokenize(keywords)),
            "overview_tokens": set(_tokenize(overview)),
            "director_tokens": set(_tokenize(director)),
            "cast_tokens": set(_tokenize(top_cast)),
            "embedding_text": MOVIE_TEXTS[index],
        }
    )


def _quality_bonus(row: dict) -> float:
    vote_average = float(row.get("vote_average") or 0.0) / 10.0
    vote_count = math.log1p(int(row.get("vote_count") or 0)) / math.log1p(MAX_VOTE_COUNT or 1)
    popularity = math.log1p(float(row.get("popularity") or 0.0)) / math.log1p(MAX_POPULARITY or 1.0)
    year = int(row.get("year") or MIN_YEAR)
    year_span = max(1, MAX_YEAR - MIN_YEAR)
    freshness = max(0.0, min(1.0, (year - MIN_YEAR) / year_span))
    return (
        0.18 * vote_average
        + 0.10 * vote_count
        + 0.08 * popularity
        + 0.04 * freshness
    )


def _rule_score(
    movie: dict,
    preference_tokens: set[str],
    penalty_words: set[str],
) -> tuple[float, dict]:
    genre_matches = sorted(preference_tokens & movie["genres_tokens"])
    keyword_matches = sorted(preference_tokens & movie["keywords_tokens"])
    overview_matches = sorted(preference_tokens & movie["overview_tokens"])
    creator_matches = sorted(
        preference_tokens & (movie["director_tokens"] | movie["cast_tokens"])
    )
    penalty_matches = sorted(
        penalty_words
        & (movie["genres_tokens"] | movie["keywords_tokens"] | movie["overview_tokens"])
    )

    raw_score = 0.0
    raw_score += 0.35 * len(genre_matches)
    raw_score += 0.25 * len(keyword_matches)
    raw_score += 0.10 * len(overview_matches)
    raw_score += 0.20 * len(creator_matches)
    raw_score -= 1.0 * len(penalty_matches)
    raw_score += _quality_bonus(movie["row"])

    if raw_score >= 0.0:
        scaled_score = 1.0 - math.exp(-raw_score)
    else:
        scaled_score = max(-1.0, raw_score)

    return scaled_score, {
        "genre_matches": genre_matches,
        "keyword_matches": keyword_matches,
        "overview_matches": overview_matches,
        "creator_matches": creator_matches,
        "penalty_matches": penalty_matches,
    }


def _history_sets(history: list[str], history_ids: list[int]) -> tuple[set[int], set[str]]:
    id_set = {int(movie_id) for movie_id in history_ids if movie_id is not None}
    title_set = {_normalize_key(title) for title in history if _normalize_key(title)}
    return id_set, title_set


def _select_candidates(
    preferences: str,
    preference_tokens: set[str],
    penalty_words: list[str],
    history: list[str],
    history_ids: list[int],
) -> list[dict]:
    query_embedding = _embed_query(preferences)
    penalty_word_set = set(penalty_words)
    history_id_set, history_title_set = _history_sets(history, history_ids)

    ranked = []
    for movie in MOVIE_FEATURES:
        row = movie["row"]
        tmdb_id = int(row["tmdb_id"])
        if tmdb_id in history_id_set:
            continue
        if movie["title_key"] in history_title_set:
            continue

        rag_score = _semantic_score(query_embedding, movie["embedding"])
        rule_score, match_details = _rule_score(
            movie,
            preference_tokens,
            penalty_word_set,
        )
        final_score = 0.6 * rag_score + 0.4 * rule_score

        ranked.append(
            {
                "row": row,
                "tmdb_id": tmdb_id,
                "rag_score": rag_score,
                "rule_score": rule_score,
                "final_score": final_score,
                "matches": match_details,
            }
        )

    ranked.sort(
        key=lambda item: (
            item["final_score"],
            item["rule_score"],
            float(item["row"].get("vote_average") or 0.0),
            int(item["row"].get("vote_count") or 0),
        ),
        reverse=True,
    )
    return ranked


def _history_text(history: list[str], history_ids: list[int]) -> str:
    if not history and not history_ids:
        return "none"
    pairs = []
    limit = max(len(history), len(history_ids))
    for index in range(limit):
        title = history[index] if index < len(history) else "unknown title"
        movie_id = history_ids[index] if index < len(history_ids) else "unknown id"
        pairs.append(f'"{title}" (tmdb_id={movie_id})')
    return ", ".join(pairs)


def _candidate_reason(match_details: dict) -> str:
    phrases = []
    if match_details["genre_matches"]:
        phrases.append("genre fit: " + ", ".join(match_details["genre_matches"][:3]))
    if match_details["keyword_matches"]:
        phrases.append("themes: " + ", ".join(match_details["keyword_matches"][:3]))
    if match_details["creator_matches"]:
        phrases.append("people: " + ", ".join(match_details["creator_matches"][:2]))
    if match_details["overview_matches"]:
        phrases.append("story cues: " + ", ".join(match_details["overview_matches"][:3]))
    return "; ".join(phrases[:3]) or "strong overall match"


def build_prompt(
    preferences: str,
    history: list[str],
    history_ids: list[int],
    penalty_words: list[str],
    shortlist: list[dict],
) -> str:
    avoid_text = "[" + ", ".join(penalty_words) + "]" if penalty_words else "[]"
    candidate_lines = []
    for item in shortlist:
        row = item["row"]
        candidate_lines.append(
            "\n".join(
                [
                    f'- tmdb_id={item["tmdb_id"]} | "{row["title"]}" ({row["year"]})',
                    f'  genres: {_clip_text(_safe_string(row.get("genres")), 120)}',
                    f'  keywords: {_clip_text(_safe_string(row.get("keywords")), 140)}',
                    f'  overview: {_clip_text(_safe_string(row.get("overview")), 220)}',
                    (
                        "  avoid hits: "
                        + (
                            ", ".join(item["matches"]["penalty_matches"][:4])
                            if item["matches"]["penalty_matches"]
                            else "none"
                        )
                    ),
                    f'  fit signals: {_candidate_reason(item["matches"])}',
                    (
                        f'  scores: rag={item["rag_score"]:.3f}, '
                        f'rule={item["rule_score"]:.3f}, final={item["final_score"]:.3f}'
                    ),
                ]
            )
        )

    history_text = _history_text(history, history_ids)
    return f"""You are a movie recommendation assistant.

Pick exactly one movie from the candidate list.
Personalize the recommendation to the user's preferences, and do not mention internal scores.

User preferences:
"{_clip_text(preferences, 500)}"

User wants to AVOID: {avoid_text}

Already watched movies to avoid:
{history_text}

Candidate movies:
{os.linesep.join(candidate_lines)}

Example of a GOOD description — natural, enthusiastic, personalized:
  Preferences: "I love mind-bending sci-fi with philosophical themes"
  Good description: "Inception will hijack your mind and never let go — a
  labyrinthine heist set inside dreams that wrestles with memory, grief, and
  reality itself. If you crave sci-fi that leaves you questioning everything
  long after the credits roll, this is exactly what you asked for."

Example of a BAD description — do NOT write like this:
  Bad: "Movie X is a strong pick because themes like Y are central to the story.
  It is also well received at 7.0/10."

Write your description like the GOOD example: conversational, specific, and
directly referencing what the user told you they want.

Return ONLY a JSON object in this exact shape:
{{
  "tmdb_id": <integer from the candidate list>,
  "description": "<1 short persuasive explanation, max 500 chars, tailored to the user's tastes>"
}}
"""


def _safe_json_loads(text: str) -> dict | None:
    if not text:
        return None
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            return None
        try:
            parsed = json.loads(match.group(0))
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            return None


def call_llm(prompt: str, timeout_seconds: float) -> dict | None:
    if timeout_seconds <= 0.25:
        return None

    api_key = os.environ.get("OLLAMA_API_KEY")
    if not api_key:
        return None

    try:
        client = ollama.Client(
            host="https://ollama.com",
            headers={"Authorization": f"Bearer {os.environ['OLLAMA_API_KEY']}"},
            timeout=timeout_seconds,
        )
        response = client.chat(
            model=MODEL,
            messages=[
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
            format="json",
            options={"temperature": 0.2, "num_predict": 220},
        )
    except Exception:
        return None

    return _safe_json_loads(_safe_string(response.message.content))


def _fallback_description(item: dict, preferences: str) -> str:
    row = item["row"]
    overview = _clip_text(_safe_string(row.get("overview")), 380)
    rating = float(row.get("vote_average") or 0.0)
    quality_note = f" Rated {rating:.1f}/10." if rating > 0 else ""
    description = f"{row['title']} — {overview}{quality_note}"
    return _clip_text(description, MAX_DESCRIPTION_CHARS)


def _validated_result(
    llm_result: dict | None,
    shortlist: list[dict],
    history: list[str],
    history_ids: list[int],
    preferences: str,
) -> dict:
    shortlist_by_id = {item["tmdb_id"]: item for item in shortlist}
    history_id_set, history_title_set = _history_sets(history, history_ids)

    if llm_result is not None:
        try:
            tmdb_id = int(llm_result.get("tmdb_id"))
        except Exception:
            tmdb_id = None

        if tmdb_id in shortlist_by_id:
            candidate = shortlist_by_id[tmdb_id]
            if (
                tmdb_id not in history_id_set
                and _normalize_key(candidate["row"]["title"]) not in history_title_set
            ):
                description = _clip_text(
                    _safe_string(llm_result.get("description")),
                    MAX_DESCRIPTION_CHARS,
                )
                if description:
                    return {"tmdb_id": tmdb_id, "description": description}

    best = shortlist[0]
    return {
        "tmdb_id": best["tmdb_id"],
        "description": _fallback_description(best, preferences),
    }


def get_recommendation(
    preferences: str,
    history: list[str],
    history_ids: list[int] = [],
) -> dict:
    """Return a dict with keys 'tmdb_id' (int) and 'description' (str)."""
    history_ids = list(history_ids or [])
    history = list(history or [])
    started_at = time.perf_counter()
    penalty_words = _extract_penalty_words(preferences)
    preference_tokens = _augmented_preference_tokens(preferences, penalty_words)

    ranked = _select_candidates(
        preferences,
        preference_tokens,
        penalty_words,
        history,
        history_ids,
    )
    if not ranked:
        raise ValueError("No valid movie candidates remain after filtering history.")

    shortlist = ranked[:MAX_SHORTLIST]
    prompt = build_prompt(
        preferences,
        history,
        history_ids,
        penalty_words,
        shortlist,
    )

    elapsed = time.perf_counter() - started_at
    remaining_budget = max(0.0, REQUEST_BUDGET_SECONDS - elapsed)
    llm_result = call_llm(prompt, min(LLM_TIMEOUT_SECONDS, remaining_budget))
    return _validated_result(llm_result, shortlist, history, history_ids, preferences)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run a local movie recommendation test."
    )
    parser.add_argument(
        "--preferences",
        type=str,
        help="User preferences text. If omitted, you will be prompted.",
    )
    parser.add_argument(
        "--history",
        type=str,
        help='Comma-separated watch history titles. Example: "The Avengers, Up"',
    )
    args = parser.parse_args()

    print("Movie recommender - type your preferences and press Enter.")
    print(
        "For watch history, enter comma-separated movie titles (or leave blank)."
    )

    preferences = (
        args.preferences.strip()
        if args.preferences and args.preferences.strip()
        else input("Preferences: ").strip()
    )
    history_raw = (
        args.history.strip()
        if args.history and args.history.strip()
        else input("Watch history (optional): ").strip()
    )
    history = (
        [title.strip() for title in history_raw.split(",") if title.strip()]
        if history_raw
        else []
    )

    print("\nThinking...\n")
    start = time.perf_counter()
    result = get_recommendation(preferences, history)
    print(result)
    elapsed = time.perf_counter() - start

    print(f"\nServed in {elapsed:.2f}s using {EMBEDDING_BACKEND['name']}")
