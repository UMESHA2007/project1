"""
Flask Backend Server for the AI-Powered FAQ Chatbot.

Serves the frontend interface and exposes REST JSON endpoints for
NLP-powered FAQ matching, suggested questions, and health diagnostics.
"""

from __future__ import annotations

from datetime import datetime, timezone

from flask import Flask, jsonify, render_template, request
from werkzeug.exceptions import HTTPException

from chatbot import FAQChatbot

app = Flask(__name__)

# Initialize the TF-IDF + Cosine Similarity FAQ chatbot once at startup
chatbot = FAQChatbot()

MAX_MESSAGE_LENGTH = 1000


@app.route("/", methods=["GET"])
def index() -> str:
    """Render the main FAQ chatbot web application."""
    return render_template("index.html")


@app.route("/api/chat", methods=["POST"])
def chat():
    """
    Process a user question and return the best matching FAQ answer as JSON.

    Expected JSON body:
        { "message": "What is TF-IDF?" }
    """
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return (
            jsonify(
                {
                    "error": "Invalid request payload. Expected a JSON object with a 'message' field."
                }
            ),
            400,
        )

    raw_message = data.get("message")
    if not isinstance(raw_message, str) or not raw_message.strip():
        return (
            jsonify({"error": "Please enter a non-empty question."}),
            400,
        )

    user_message = raw_message.strip()
    if len(user_message) > MAX_MESSAGE_LENGTH:
        return (
            jsonify(
                {
                    "error": f"Question is too long. Maximum allowed length is {MAX_MESSAGE_LENGTH} characters."
                }
            ),
            400,
        )

    result = chatbot.get_response(user_message)
    payload = result.to_dict()
    payload["timestamp"] = datetime.now(timezone.utc).isoformat()
    return jsonify(payload), 200


@app.route("/api/faqs", methods=["GET"])
def get_faqs():
    """Return all available FAQ prompts and topic categories for suggestions."""
    faqs = chatbot.get_faqs()
    categories = chatbot.get_categories()
    return (
        jsonify(
            {
                "faqs": faqs,
                "categories": categories,
                "total": len(faqs),
            }
        ),
        200,
    )


@app.route("/api/health", methods=["GET"])
def health_check():
    """Return service status and NLP engine readiness."""
    return (
        jsonify(
            {
                "status": "ok",
                "faq_count": len(chatbot.faqs),
                "nltk_resources": chatbot._nltk_status,
            }
        ),
        200,
    )


@app.errorhandler(HTTPException)
def handle_http_exception(error: HTTPException):
    """Return JSON errors for API routes and standard responses otherwise."""
    if request.path.startswith("/api/"):
        return jsonify({"error": error.description or "HTTP error"}), error.code
    return error


@app.errorhandler(Exception)
def handle_unexpected_error(error: Exception):
    """Handle unexpected server errors gracefully with JSON for API requests."""
    app.logger.exception("Unhandled error during request: %s", error)
    if request.path.startswith("/api/"):
        return (
            jsonify({"error": "An internal server error occurred. Please try again."}),
            500,
        )
    return jsonify({"error": "Internal server error"}), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
