"""CodeAlpha AI Internship — FAQ Chatbot (Task 2).

Matching approach:
1. Load the FAQ question/answer pairs from faqs.json.
2. Preprocess text with NLTK: lowercase, tokenize, drop stopwords and
   punctuation (with a small built-in fallback if the NLTK data files
   are not available on the machine).
3. Vectorize the FAQ questions with scikit-learn's TF-IDF vectorizer
   (using the same preprocessing as its tokenizer).
4. Match a user question with cosine similarity and return the answer
   of the most similar FAQ when the score is above the threshold;
   otherwise return a polite fallback with example questions.
"""

import json
import os
import re
import string

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------------------------------------------------------
# NLTK setup (tokenizer + stopwords). If the data files are missing we try
# to download them once; if that fails we fall back to a simple regex
# tokenizer and a small built-in stopword list so the bot still works.
# ---------------------------------------------------------------------------
try:
    import nltk

    try:
        nltk.data.find("tokenizers/punkt")
    except LookupError:
        nltk.download("punkt", quiet=True)
    try:
        # NLTK >= 3.9 word_tokenize needs the tabular Punkt data.
        nltk.data.find("tokenizers/punkt_tab")
    except LookupError:
        nltk.download("punkt_tab", quiet=True)
    try:
        nltk.data.find("corpora/stopwords")
    except LookupError:
        nltk.download("stopwords", quiet=True)

    from nltk.corpus import stopwords as nltk_stopwords
    from nltk.tokenize import word_tokenize as nltk_word_tokenize

    _NLTK_OK = True
    _STOPWORDS = set(nltk_stopwords.words("english"))
except Exception:  # pragma: no cover - environment dependent
    _NLTK_OK = False
    _STOPWORDS = {
        "a", "an", "the", "is", "are", "was", "were", "am", "be", "been",
        "being", "do", "does", "did", "doing", "have", "has", "had",
        "having", "i", "me", "my", "we", "our", "you", "your", "he",
        "she", "it", "its", "they", "them", "their", "what", "which",
        "who", "whom", "this", "that", "these", "those", "and", "or",
        "but", "if", "then", "else", "when", "where", "why", "how",
        "all", "any", "both", "each", "few", "more", "most", "other",
        "some", "such", "no", "nor", "not", "only", "own", "same", "so",
        "than", "too", "very", "can", "could", "will", "would", "shall",
        "should", "may", "might", "must", "of", "at", "by", "for",
        "with", "about", "into", "through", "after", "over", "between",
        "out", "against", "during", "without", "before", "under",
        "around", "among", "to", "from", "in", "on", "of", "is", "are",
    }

_PUNCT = set(string.punctuation)

# Similarity threshold: below this we answer with the fallback message.
SIMILARITY_THRESHOLD = 0.2

# Example questions shown in the fallback message.
EXAMPLE_QUESTIONS = [
    "How many tasks do I need to complete to get the certificate?",
    "How do I submit my completed task?",
    "What is Task 2 of the AI internship?",
]

FALLBACK_ANSWER = (
    "I don't have an answer for that. I can only answer questions about "
    "the CodeAlpha AI Internship — for example:\n"
    + "\n".join("• " + q for q in EXAMPLE_QUESTIONS)
)


def preprocess(text):
    """Lowercase, tokenize, remove stopwords and punctuation.

    Returns a list of cleaned tokens. Used both by NLTK preprocessing
    and as the tokenizer for the TF-IDF vectorizer.
    """
    text = text.lower()
    if _NLTK_OK:
        tokens = nltk_word_tokenize(text)
    else:
        tokens = re.findall(r"[a-z0-9]+", text)
    cleaned = [
        tok for tok in tokens
        if tok not in _STOPWORDS and tok not in _PUNCT and tok.isalnum()
    ]
    return cleaned


class FAQChatbot:
    """TF-IDF + cosine-similarity matcher over the FAQ list."""

    def __init__(self, faq_path=None):
        if faq_path is None:
            faq_path = os.path.join(os.path.dirname(__file__), "faqs.json")
        with open(faq_path, "r", encoding="utf-8") as f:
            self.faqs = json.load(f)

        self.questions = [item["question"] for item in self.faqs]
        # TF-IDF over the FAQ questions, using our NLTK preprocessing
        # as the tokenizer. lowercase=False because preprocess() already
        # lowercases; token_pattern is ignored when a tokenizer is given.
        self.vectorizer = TfidfVectorizer(
            tokenizer=preprocess, lowercase=False, token_pattern=None
        )
        self.question_vectors = self.vectorizer.fit_transform(self.questions)

    def get_answer(self, user_question):
        """Return (answer, matched_question, similarity_score).

        If the best similarity is below SIMILARITY_THRESHOLD, the
        answer is the polite fallback and matched_question is None.
        """
        user_question = (user_question or "").strip()
        if not user_question:
            return FALLBACK_ANSWER, None, 0.0

        user_vector = self.vectorizer.transform([user_question])
        similarities = cosine_similarity(user_vector, self.question_vectors)[0]
        best_idx = int(similarities.argmax())
        best_score = float(similarities[best_idx])

        if best_score < SIMILARITY_THRESHOLD:
            return FALLBACK_ANSWER, None, best_score

        matched = self.faqs[best_idx]
        return matched["answer"], matched["question"], best_score

    def answer(self, user_question):
        """Convenience wrapper returning just the answer string."""
        ans, _, _ = self.get_answer(user_question)
        return ans


if __name__ == "__main__":
    bot = FAQChatbot()
    print(f"Loaded {len(bot.faqs)} FAQs (NLTK available: {_NLTK_OK}).")
    print("Type a question (or 'quit' to exit).")
    while True:
        try:
            q = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q.lower() in ("quit", "exit"):
            break
        ans, matched, score = bot.get_answer(q)
        print(f"Bot (score={score:.2f}, matched={matched!r}): {ans}")
