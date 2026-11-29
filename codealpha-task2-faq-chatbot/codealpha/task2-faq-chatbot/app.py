"""CodeAlpha AI Internship — FAQ Chatbot (Task 2).

Flask web app. The chat UI at / serves templates/index.html; the
frontend sends the user's message to /ask as JSON and the reply comes
from the FAQ matcher in chatbot.py (TF-IDF + cosine similarity).
No answer is hardcoded for arbitrary questions — every reply is
produced by the matcher, with a polite fallback below the threshold.
"""

from flask import Flask, jsonify, render_template, request

from chatbot import EXAMPLE_QUESTIONS, FAQChatbot

app = Flask(__name__)
bot = FAQChatbot()


@app.route("/")
def index():
    return render_template("index.html", examples=EXAMPLE_QUESTIONS)


@app.route("/ask", methods=["POST"])
def ask():
    data = request.get_json(silent=True) or {}
    question = (data.get("message") or "").strip()
    if not question:
        return jsonify({"answer": "Please type a question first.", "score": 0.0}), 400
    answer, matched_question, score = bot.get_answer(question)
    return jsonify({
        "answer": answer,
        "matched_question": matched_question,
        "score": round(score, 3),
    })


@app.route("/health")
def health():
    return jsonify({"status": "ok", "faqs": len(bot.faqs)})


if __name__ == "__main__":
    # 0.0.0.0 so it is reachable on the local network as well.
    app.run(host="0.0.0.0", port=5000, debug=True)
