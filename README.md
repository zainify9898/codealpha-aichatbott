# CodeAlpha AI Internship — Chatbot for FAQs (Task 2)

A FAQ chatbot for the **CodeAlpha AI Internship**. Ask it questions about the
internship — tasks, certificate, submission, LinkedIn/GitHub requirements,
perks, contact details — and it replies with the best matching answer from
its FAQ collection.

## How it works

1. **FAQs** — 29 question/answer pairs about the CodeAlpha AI Internship
   are stored in `faqs.json`.
2. **Preprocessing (NLTK)** — each question is lowercased, tokenized
   (`nltk.word_tokenize`), and stopwords + punctuation are removed.
3. **Matching (scikit-learn)** — the FAQ questions are vectorized with
   **TF-IDF** (using the same NLTK preprocessing as the tokenizer).
   A user question is vectorized the same way and compared with
   **cosine similarity**; the most similar FAQ's answer is returned.
4. **Threshold** — if the best similarity is below `0.2`, the bot gives a
   polite fallback instead of a random/unrelated answer, with example
   questions to try.
5. **Chat UI** — a Flask web app (`app.py`) serves a simple chat
   interface (`templates/index.html` + `static/`). Replies come only from
   the matcher above; nothing is hardcoded for arbitrary questions.

## Project structure

```
task2-faq-chatbot/
├── app.py               # Flask app (serves the UI, /ask endpoint)
├── chatbot.py           # FAQ loading, NLTK preprocessing, TF-IDF + cosine matching
├── faqs.json            # 29 Q&A pairs about the CodeAlpha AI Internship
├── requirements.txt     # Pinned dependencies
├── README.md
├── templates/
│   └── index.html       # Chat interface
└── static/
    ├── style.css
    └── script.js
```

## Install

```bash
cd task2-faq-chatbot
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

On first run, NLTK downloads the small `punkt`, `punkt_tab` tokenizer and
`stopwords` data files automatically (see `chatbot.py`). If there is no
internet, the bot falls back to a regex tokenizer + a built-in stopword
list and still works.

## Run

```bash
python app.py
```

Then open http://127.0.0.1:5000 in your browser and start chatting.

You can also use the chatbot directly from the terminal:

```bash
python chatbot.py
```

## API

- `GET /` — chat UI
- `POST /ask` — JSON `{"message": "..."}` → JSON
  `{"answer": "...", "matched_question": "...", "score": 0.85}`
- `GET /health` — `{"status": "ok", "faqs": 29}`

## Notes

- All FAQ answers are based on the official CodeAlpha internship
  instructions (offer letter, certificate, submission form, LinkedIn /
  GitHub rules). Where the instructions do not state a detail (e.g. the
  exact internship duration), the answer says where to check instead of
  inventing a number.
- No API keys or external services are used — matching is fully local.
