"""
NLP Engine for the AI-Powered FAQ Chatbot.

Uses NLTK for text preprocessing (tokenization, stopword removal, lemmatization)
and Scikit-learn's TfidfVectorizer + cosine_similarity to find the most relevant
FAQ answer for a user's query.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Any

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Exact fallback message required when cosine similarity is below threshold
FALLBACK_MESSAGE = (
    "Sorry, I couldn't understand your question. Please try another question."
)

# Minimum cosine similarity score required to consider an FAQ a match.
# Tuned for short FAQ questions with unigram + bigram TF-IDF vectors.
DEFAULT_SIMILARITY_THRESHOLD = 0.18

# Comprehensive FAQ dataset covering 8 core Computer Science & AI topics (32 FAQs)
FAQ_DATASET: list[dict[str, str]] = [
    # --- Python Programming ---
    {
        "id": "py-1",
        "category": "Python",
        "question": "What is Python and why is it popular?",
        "answer": (
            "Python is a high-level, interpreted, general-purpose programming language "
            "known for its clean, readable syntax. It is popular for web development, "
            "data science, AI, automation, and scripting thanks to its vast standard "
            "library and rich ecosystem of packages like NumPy, Pandas, and Flask."
        ),
    },
    {
        "id": "py-2",
        "category": "Python",
        "question": "What is the difference between a list and a tuple in Python?",
        "answer": (
            "In Python, a list is mutable (you can add, remove, or change elements after "
            "creation) and is defined using square brackets []. A tuple is immutable "
            "(cannot be modified once created), uses parentheses (), and is generally "
            "faster and safer for fixed collections of data."
        ),
    },
    {
        "id": "py-3",
        "category": "Python",
        "question": "What are Python decorators and how do they work?",
        "answer": (
            "A Python decorator is a function that takes another function (or class) as an "
            "argument, adds extra behavior without modifying its source code, and returns "
            "a new wrapper function. Decorators use the @decorator_name syntax and are "
            "commonly used for logging, authentication, caching, and Flask route definitions."
        ),
    },
    {
        "id": "py-4",
        "category": "Python",
        "question": "What is a virtual environment in Python?",
        "answer": (
            "A Python virtual environment (created with 'python -m venv venv') is an "
            "isolated workspace that keeps a project's dependencies separate from the "
            "global Python installation. This prevents version conflicts between projects."
        ),
    },
    # --- Java Programming ---
    {
        "id": "java-1",
        "category": "Java",
        "question": "What is Java and how does JVM work?",
        "answer": (
            "Java is an object-oriented, platform-independent programming language. Java "
            "source code is compiled into bytecode (.class files), which the Java Virtual "
            "Machine (JVM) executes on any operating system—enabling Java's 'Write Once, "
            "Run Anywhere' principle."
        ),
    },
    {
        "id": "java-2",
        "category": "Java",
        "question": "What is the difference between JDK, JRE, and JVM?",
        "answer": (
            "The JVM (Java Virtual Machine) runs Java bytecode. The JRE (Java Runtime "
            "Environment) includes the JVM plus core libraries needed to run Java apps. "
            "The JDK (Java Development Kit) contains the JRE along with development tools "
            "like the javac compiler and debugger needed to build Java applications."
        ),
    },
    {
        "id": "java-3",
        "category": "Java",
        "question": "What are the main principles of Object-Oriented Programming in Java?",
        "answer": (
            "The four core OOP principles in Java are Encapsulation (bundling data and "
            "methods with access modifiers), Inheritance (reusing properties from a parent "
            "class), Polymorphism (one interface, multiple implementations via overriding/"
            "overloading), and Abstraction (hiding complexity using abstract classes and interfaces)."
        ),
    },
    {
        "id": "java-4",
        "category": "Java",
        "question": "What is the difference between an interface and an abstract class in Java?",
        "answer": (
            "An abstract class can have constructors, instance fields, and both abstract "
            "and concrete methods, and a class can extend only one abstract class. An "
            "interface defines a contract of methods (plus default/static methods) and a "
            "class can implement multiple interfaces."
        ),
    },
    # --- HTML & CSS ---
    {
        "id": "web-1",
        "category": "HTML & CSS",
        "question": "What is the difference between HTML and CSS?",
        "answer": (
            "HTML (HyperText Markup Language) defines the structure and semantic content "
            "of a web page (headings, paragraphs, forms, buttons), while CSS (Cascading "
            "Style Sheets) controls its visual presentation—colors, typography, spacing, "
            "animations, and responsive layout."
        ),
    },
    {
        "id": "web-2",
        "category": "HTML & CSS",
        "question": "What is the CSS Box Model?",
        "answer": (
            "The CSS Box Model describes the rectangular layout box around every HTML "
            "element. From inside out, it consists of four layers: Content, Padding "
            "(inner spacing), Border, and Margin (outer spacing between elements)."
        ),
    },
    {
        "id": "web-3",
        "category": "HTML & CSS",
        "question": "What is the difference between Flexbox and CSS Grid?",
        "answer": (
            "Flexbox is a one-dimensional layout system ideal for aligning items in a "
            "single row or column (like navbars or chat headers). CSS Grid is a "
            "two-dimensional layout system designed for complex page layouts involving "
            "both rows and columns simultaneously."
        ),
    },
    {
        "id": "web-4",
        "category": "HTML & CSS",
        "question": "What is responsive web design and how do media queries work?",
        "answer": (
            "Responsive web design ensures a website adapts smoothly to desktops, tablets, "
            "and mobile screens. CSS media queries (such as @media (max-width: 768px)) "
            "apply conditional styles based on viewport width, orientation, or device traits."
        ),
    },
    # --- Artificial Intelligence ---
    {
        "id": "ai-1",
        "category": "Artificial Intelligence",
        "question": "What is Artificial Intelligence?",
        "answer": (
            "Artificial Intelligence (AI) is a branch of computer science focused on "
            "building systems capable of performing tasks that typically require human "
            "intelligence—such as reasoning, learning, perception, language understanding, "
            "and decision-making."
        ),
    },
    {
        "id": "ai-2",
        "category": "Artificial Intelligence",
        "question": "What is the difference between Narrow AI and General AI?",
        "answer": (
            "Narrow AI (Weak AI) is designed to excel at a specific task, such as speech "
            "recognition, chess, or FAQ matching. General AI (AGI) is a theoretical form "
            "of AI that could understand, learn, and perform any intellectual task a human can."
        ),
    },
    {
        "id": "ai-3",
        "category": "Artificial Intelligence",
        "question": "How are AI, Machine Learning, and Deep Learning related?",
        "answer": (
            "AI is the broad umbrella of creating intelligent machines. Machine Learning "
            "(ML) is a subset of AI where systems learn patterns from data instead of "
            "explicit rules. Deep Learning is a subset of ML that uses multi-layered "
            "artificial neural networks to learn complex representations."
        ),
    },
    {
        "id": "ai-4",
        "category": "Artificial Intelligence",
        "question": "What are some real-world applications of Artificial Intelligence?",
        "answer": (
            "AI powers virtual assistants, customer-support chatbots, medical image "
            "diagnostics, recommendation engines (Netflix, Spotify), fraud detection, "
            "autonomous vehicles, and real-time language translation."
        ),
    },
    # --- Machine Learning ---
    {
        "id": "ml-1",
        "category": "Machine Learning",
        "question": "What is Machine Learning and how does it work?",
        "answer": (
            "Machine Learning is a field of AI where algorithms analyze historical data, "
            "identify statistical patterns, and build mathematical models to make "
            "predictions or decisions on new, unseen data without being explicitly programmed."
        ),
    },
    {
        "id": "ml-2",
        "category": "Machine Learning",
        "question": "What is the difference between supervised and unsupervised learning?",
        "answer": (
            "Supervised learning trains models on labeled data (inputs paired with known "
            "outputs) for tasks like classification and regression. Unsupervised learning "
            "discovers hidden structure in unlabeled data, such as customer clustering or "
            "dimensionality reduction."
        ),
    },
    {
        "id": "ml-3",
        "category": "Machine Learning",
        "question": "What is overfitting in Machine Learning and how can you prevent it?",
        "answer": (
            "Overfitting happens when a model memorizes noise in the training data and "
            "performs poorly on new test data. You can prevent it using more training data, "
            "cross-validation, regularization (L1/L2), dropout, or simpler model architectures."
        ),
    },
    {
        "id": "ml-4",
        "category": "Machine Learning",
        "question": "What is Scikit-learn used for?",
        "answer": (
            "Scikit-learn is a widely used open-source Python library for classical "
            "machine learning. It provides efficient tools for classification, regression, "
            "clustering, TF-IDF text feature extraction, model evaluation, and preprocessing."
        ),
    },
    # --- Natural Language Processing ---
    {
        "id": "nlp-1",
        "category": "NLP",
        "question": "What is Natural Language Processing (NLP)?",
        "answer": (
            "Natural Language Processing (NLP) is a subfield of AI that enables computers "
            "to read, understand, interpret, and generate human language. It combines "
            "computational linguistics with machine learning for chatbots, search engines, "
            "sentiment analysis, and translation."
        ),
    },
    {
        "id": "nlp-2",
        "category": "NLP",
        "question": "What is TF-IDF and why is it used in NLP?",
        "answer": (
            "TF-IDF (Term Frequency-Inverse Document Frequency) is a numerical weighting "
            "technique that converts text into vectors. It increases a word's weight when "
            "it appears frequently in a document (TF) but scales it down if it is common "
            "across all documents (IDF), highlighting distinctive keywords."
        ),
    },
    {
        "id": "nlp-3",
        "category": "NLP",
        "question": "How does Cosine Similarity work in text matching?",
        "answer": (
            "Cosine Similarity measures the cosine of the angle between two non-zero "
            "vectors (such as TF-IDF vectors of a user query and an FAQ question). A score "
            "of 1.0 means identical direction/meaning, while 0.0 means no shared terms—making "
            "it ideal for comparing texts regardless of length."
        ),
    },
    {
        "id": "nlp-4",
        "category": "NLP",
        "question": "What is the difference between stemming and lemmatization in NLTK?",
        "answer": (
            "Stemming chops off word suffixes heuristically (e.g., 'running' -> 'run', "
            "'studies' -> 'studi'), which can produce non-words. Lemmatization uses a "
            "vocabulary and morphological analysis (such as NLTK's WordNetLemmatizer) to "
            "return the valid dictionary base form (lemma), like 'better' -> 'good' or "
            "'studies' -> 'study'."
        ),
    },
    # --- Databases ---
    {
        "id": "db-1",
        "category": "Databases",
        "question": "What is the difference between SQL and NoSQL databases?",
        "answer": (
            "SQL (relational) databases like PostgreSQL and MySQL store structured data "
            "in tables with predefined schemas and support ACID transactions. NoSQL "
            "databases like MongoDB and Redis store flexible documents, key-value pairs, "
            "or graphs and scale horizontally for unstructured or rapidly changing data."
        ),
    },
    {
        "id": "db-2",
        "category": "Databases",
        "question": "What is database normalization?",
        "answer": (
            "Database normalization is the process of organizing relational tables and "
            "columns to reduce data redundancy and prevent update anomalies. Common stages "
            "include First (1NF), Second (2NF), and Third Normal Form (3NF)."
        ),
    },
    {
        "id": "db-3",
        "category": "Databases",
        "question": "What is a primary key and a foreign key in SQL?",
        "answer": (
            "A primary key uniquely identifies each row in a database table and cannot "
            "be NULL. A foreign key is a column in one table that references the primary "
            "key of another table, enforcing referential integrity between related tables."
        ),
    },
    {
        "id": "db-4",
        "category": "Databases",
        "question": "What are database indexes and why do they improve query speed?",
        "answer": (
            "A database index is a specialized data structure (commonly a B-Tree) that "
            "allows the database engine to locate rows quickly without scanning the "
            "entire table, drastically speeding up SELECT queries at a small cost to "
            "write performance and storage."
        ),
    },
    # --- Computer Science ---
    {
        "id": "cs-1",
        "category": "Computer Science",
        "question": "What are data structures and algorithms?",
        "answer": (
            "Data structures are organized ways to store and manage data (such as arrays, "
            "linked lists, stacks, queues, hash tables, trees, and graphs). Algorithms "
            "are step-by-step procedures for solving problems efficiently using those "
            "structures."
        ),
    },
    {
        "id": "cs-2",
        "category": "Computer Science",
        "question": "What is Big O notation in Computer Science?",
        "answer": (
            "Big O notation describes the upper bound of an algorithm's time or space "
            "complexity as the input size (n) grows. For example, O(1) is constant time, "
            "O(log n) is logarithmic (binary search), O(n) is linear, and O(n^2) is "
            "quadratic."
        ),
    },
    {
        "id": "cs-3",
        "category": "Computer Science",
        "question": "What is the difference between HTTP and HTTPS?",
        "answer": (
            "HTTP (HyperText Transfer Protocol) transfers web data in plain text. HTTPS "
            "(HTTP Secure) encrypts the communication between browser and server using "
            "TLS/SSL certificates, protecting privacy and data integrity."
        ),
    },
    {
        "id": "cs-4",
        "category": "Computer Science",
        "question": "What is an API and how does a REST API work?",
        "answer": (
            "An API (Application Programming Interface) defines how software components "
            "communicate. A REST API uses standard HTTP methods—GET, POST, PUT, DELETE—"
            "over URLs to exchange stateless data, typically formatted as JSON, between "
            "a frontend client and a backend server."
        ),
    },
]

# Minimal fallback English stopwords in case NLTK corpus cannot be downloaded offline
FALLBACK_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
        "have", "how", "i", "in", "is", "it", "its", "of", "on", "or", "that",
        "the", "their", "this", "to", "was", "were", "what", "when", "where",
        "which", "who", "why", "will", "with", "you", "your",
    }
)


def _has_nltk_resource(*paths: str) -> bool:
    """Return True if any of the given NLTK data paths already exist locally."""
    for path in paths:
        try:
            nltk.data.find(path)
            return True
        except LookupError:
            continue
    return False


def _ensure_nltk_resources() -> dict[str, bool]:
    """Ensure required NLTK corpora and tokenizers are available."""
    status = {"punkt": False, "stopwords": False, "wordnet": False}

    # Check tokenizer (punkt_tab in modern NLTK, fallback to punkt)
    if _has_nltk_resource("tokenizers/punkt_tab", "tokenizers/punkt_tab.zip", "tokenizers/punkt", "tokenizers/punkt.zip"):
        status["punkt"] = True
    else:
        for pkg, path in (("punkt_tab", "tokenizers/punkt_tab"), ("punkt", "tokenizers/punkt")):
            try:
                nltk.download(pkg, quiet=True)
                if _has_nltk_resource(path, f"{path}.zip"):
                    status["punkt"] = True
                    break
            except Exception:
                pass

    # Check stopwords corpus
    if _has_nltk_resource("corpora/stopwords", "corpora/stopwords.zip"):
        status["stopwords"] = True
    else:
        try:
            nltk.download("stopwords", quiet=True)
            status["stopwords"] = _has_nltk_resource("corpora/stopwords", "corpora/stopwords.zip")
        except Exception:
            pass

    # Check WordNet + OMW corpora (often stored as .zip archives)
    if _has_nltk_resource("corpora/wordnet", "corpora/wordnet.zip"):
        status["wordnet"] = True
    else:
        for pkg in ("wordnet", "omw-1.4"):
            try:
                nltk.download(pkg, quiet=True)
            except Exception:
                pass
        status["wordnet"] = _has_nltk_resource("corpora/wordnet", "corpora/wordnet.zip")

    return status


@dataclass
class ChatResponse:
    """Structured result returned by the FAQ chatbot engine."""

    answer: str
    matched: bool
    matched_question: str | None
    category: str | None
    confidence: float
    response_time_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "answer": self.answer,
            "matched": self.matched,
            "matched_question": self.matched_question,
            "category": self.category,
            "confidence": round(self.confidence, 4),
            "response_time_ms": round(self.response_time_ms, 2),
        }


class FAQChatbot:
    """TF-IDF + Cosine Similarity FAQ retrieval chatbot powered by NLTK & Scikit-learn."""

    def __init__(
        self,
        faqs: list[dict[str, str]] | None = None,
        similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
    ) -> None:
        self.faqs = faqs if faqs is not None else FAQ_DATASET
        self.similarity_threshold = similarity_threshold

        self._nltk_status = _ensure_nltk_resources()
        self._lemmatizer = (
            WordNetLemmatizer() if self._nltk_status["wordnet"] else None
        )
        self._stop_words = (
            set(stopwords.words("english"))
            if self._nltk_status["stopwords"]
            else set(FALLBACK_STOPWORDS)
        )

        # Preserve technical acronyms & short meaningful terms if not in stopwords
        # while ensuring common question words don't dominate similarity scores.
        self._stop_words.update({"explain", "tell", "describe", "mean", "means", "give"})

        # Preprocess all FAQ questions and build the TF-IDF matrix
        self._processed_questions = [
            self.preprocess_text(faq["question"]) for faq in self.faqs
        ]
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True,
        )
        self.faq_tfidf_matrix = self.vectorizer.fit_transform(self._processed_questions)

    def preprocess_text(self, text: str) -> str:
        """
        Clean and normalize input text using NLTK:
        1. Lowercase and normalize special technical terms (e.g., TF-IDF, Big O).
        2. Tokenize with NLTK word_tokenize (regex fallback if punkt unavailable).
        3. Strip punctuation and non-alphanumeric tokens.
        4. Remove English stopwords.
        5. Lemmatize tokens with NLTK WordNetLemmatizer.
        """
        if not text or not isinstance(text, str):
            return ""

        cleaned = text.lower().strip()
        # Normalize hyphenated terms like "tf-idf" or "non-zero" into spaces
        cleaned = re.sub(r"[-/]", " ", cleaned)
        # Keep letters and digits only
        cleaned = re.sub(r"[^a-z0-9\s]", " ", cleaned)

        if self._nltk_status["punkt"]:
            try:
                tokens = word_tokenize(cleaned)
            except LookupError:
                tokens = re.findall(r"[a-z0-9]+", cleaned)
        else:
            tokens = re.findall(r"[a-z0-9]+", cleaned)

        processed_tokens: list[str] = []
        for token in tokens:
            if not token or token in self._stop_words:
                continue
            if self._lemmatizer is not None:
                try:
                    # Lemmatize both verb and noun forms for better matching
                    lemma = self._lemmatizer.lemmatize(token, pos="v")
                    lemma = self._lemmatizer.lemmatize(lemma, pos="n")
                    token = lemma
                except LookupError:
                    pass
            if token not in self._stop_words:
                processed_tokens.append(token)

        return " ".join(processed_tokens)

    def get_response(self, user_query: str) -> ChatResponse:
        """
        Find the most relevant FAQ answer for a user query using cosine similarity.
        Returns the fallback message if similarity is below `self.similarity_threshold`.
        """
        start_time = time.perf_counter()

        processed_query = self.preprocess_text(user_query)
        if not processed_query:
            elapsed_ms = (time.perf_counter() - start_time) * 1000
            return ChatResponse(
                answer=FALLBACK_MESSAGE,
                matched=False,
                matched_question=None,
                category=None,
                confidence=0.0,
                response_time_ms=elapsed_ms,
            )

        query_vector = self.vectorizer.transform([processed_query])
        similarities = cosine_similarity(query_vector, self.faq_tfidf_matrix).flatten()

        best_index = int(similarities.argmax())
        best_score = float(similarities[best_index])
        elapsed_ms = (time.perf_counter() - start_time) * 1000

        if best_score < self.similarity_threshold:
            return ChatResponse(
                answer=FALLBACK_MESSAGE,
                matched=False,
                matched_question=None,
                category=None,
                confidence=best_score,
                response_time_ms=elapsed_ms,
            )

        matched_faq = self.faqs[best_index]
        return ChatResponse(
            answer=matched_faq["answer"],
            matched=True,
            matched_question=matched_faq["question"],
            category=matched_faq["category"],
            confidence=best_score,
            response_time_ms=elapsed_ms,
        )

    def get_faqs(self) -> list[dict[str, str]]:
        """Return the FAQ list (id, category, question) for suggested prompts."""
        return [
            {
                "id": faq["id"],
                "category": faq["category"],
                "question": faq["question"],
            }
            for faq in self.faqs
        ]

    def get_categories(self) -> list[str]:
        """Return unique FAQ categories in dataset order."""
        seen: set[str] = set()
        categories: list[str] = []
        for faq in self.faqs:
            cat = faq["category"]
            if cat not in seen:
                seen.add(cat)
                categories.append(cat)
        return categories
