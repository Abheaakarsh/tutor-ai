import re
import time
import urllib.parse

import requests
from bs4 import BeautifulSoup
from flask import Flask, jsonify, render_template_string, request
from pydantic import BaseModel
from google import genai
from google.genai import types
from google.genai.errors import APIError


# --- Configuration (Hardcode your API key here) ---

GEMINI_API_KEY = ""

# Automatically falls back to the next model on 503 (high demand) or 429 errors
FALLBACK_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.6-flash",
    "gemini-3.8-flash",
    "gemini-4-hydrogen",
    "gemini-3.1-flash-lite",
]

PORT = 5000
app = Flask(__name__)


# --- Structured Output Schemas (AI Questions Only) ---

class QuestionItem(BaseModel):
    question: str
    options: list[str]
    correct_letter: str
    scrape_keyword: str


class QuizSet(BaseModel):
    questions: list[QuestionItem]


# --- 1. AI Module: Question Generation ONLY (with 503 Auto-Fallback) ---

def generate_questions(topic: str, num_questions: int) -> tuple[list[dict], str]:
    if not GEMINI_API_KEY.strip() or GEMINI_API_KEY == "YOUR_GEMINI_API_KEY_HERE":
        raise ValueError("Replace GEMINI_API_KEY at the top of app.py with your actual Gemini API key.")

    client = genai.Client(api_key=GEMINI_API_KEY)
    prompt = (
        f"Generate {num_questions} multiple-choice questions about '{topic}'. "
        "Provide 4 options labeled 'A) ...', 'B) ...', 'C) ...', 'D) ...', "
        "the single correct letter (A, B, C, or D), and a concise Wikipedia article "
        "title or concept in 'scrape_keyword' that explains the correct answer. "
        "Do NOT generate any explanations."
    )

    last_error = None
    for model_name in FALLBACK_MODELS:
        for attempt in range(2):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=QuizSet,
                        temperature=0.7,
                    ),
                )
                quiz_data = QuizSet.model_validate_json(response.text)
                return [q.model_dump() for q in quiz_data.questions], model_name
            except APIError as e:
                last_error = e
                # Retry briefly on 503/429, then move to the next model
                if e.code in (429, 500, 503, 504):
                    time.sleep(1.0 * (attempt + 1))
                    continue
                raise
            except Exception as e:
                last_error = e
                break

    raise RuntimeError(f"All models are currently busy or unavailable. Last error: {last_error}")


# --- 2. Scraper Module: Explanation Retrieval ONLY ---

HEADERS = {
    "User-Agent": "AIQuizScraper/1.0 (Educational Project; contact@example.com)"
}


def clean_text(text: str) -> str:
    text = re.sub(r"\[[^\]]*\]", "", text)
    return re.sub(r"\s+", " ", text).strip()


def scrape_explanation(keyword: str, max_paragraphs: int = 2) -> dict:
    encoded_query = urllib.parse.quote(keyword)
    search_url = f"https://en.wikipedia.org/w/index.php?search={encoded_query}"

    try:
        response = requests.get(search_url, headers=HEADERS, timeout=10)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, "html.parser")

        if "Special:Search" in response.url or "/wiki/" not in response.url:
            first_result = soup.select_one(".mw-search-result-heading a")
            if not first_result or not first_result.get("href"):
                return {
                    "title": keyword,
                    "explanation": f"No web article found for '{keyword}'.",
                    "source_url": search_url,
                }

            article_url = "https://en.wikipedia.org" + first_result["href"]
            response = requests.get(article_url, headers=HEADERS, timeout=10)
            response.raise_for_status()
            soup = BeautifulSoup(response.text, "html.parser")
        else:
            article_url = response.url

        heading = soup.find("h1", id="firstHeading")
        article_title = heading.get_text(strip=True) if heading else keyword

        content_div = soup.find("div", id="mw-content-text")
        if not content_div:
            return {
                "title": article_title,
                "explanation": "Could not parse article content.",
                "source_url": article_url,
            }

        paragraphs = []
        for p in content_div.find_all("p"):
            if p.find_parent("table"):
                continue
            cleaned = clean_text(p.get_text())
            if len(cleaned) > 60:
                paragraphs.append(cleaned)
            if len(paragraphs) >= max_paragraphs:
                break

        explanation = (
            "\n\n".join(paragraphs)
            if paragraphs
            else "Article found, but no summary paragraphs could be extracted."
        )
        return {
            "title": article_title,
            "explanation": explanation,
            "source_url": article_url,
        }

    except requests.RequestException as e:
        return {
            "title": keyword,
            "explanation": f"Scraping failed due to a network error: {e}",
            "source_url": search_url,
        }


# --- 3. API Routes ---

@app.route("/")
def index():
    return render_template_string(HTML_TEMPLATE)


@app.route("/api/search", methods=["POST"])
def api_search():
    data = request.get_json(silent=True) or {}
    query = (data.get("query") or "").strip()
    if not query:
        return jsonify({"error": "Please enter a topic to search."}), 400
    max_p = min(max(int(data.get("paragraphs", 4)), 1), 6)
    return jsonify(scrape_explanation(query, max_paragraphs=max_p))


@app.route("/api/quiz", methods=["POST"])
def api_quiz():
    data = request.get_json(silent=True) or {}
    topic = (data.get("topic") or "").strip()
    count = min(max(int(data.get("count", 3)), 1), 10)
    if not topic:
        return jsonify({"error": "Please enter a topic to generate a quiz."}), 400

    try:
        questions, model_used = generate_questions(topic, count)
        return jsonify({"questions": questions, "model": model_used, "topic": topic})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# --- 4. macOS-Inspired Frosted Glass Frontend ---

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>QuizScraper AI</title>
  <style>
    :root {
      --glass-alpha: 0.72;
      --card-alpha: 0.58;
      --border: rgba(255, 255, 255, 0.14);
      --text: #f5f5f7;
      --muted: #a1a1aa;
      --blue: #0a84ff;
      --blue-hover: #3399ff;
      --purple: #bf5af2;
      --purple-hover: #d17af8;
      --green: #30d158;
      --red: #ff453a;
    }

    * { box-sizing: border-box; margin: 0; padding: 0; }

    body {
      min-height: 100vh;
      font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "Segoe UI", Roboto, sans-serif;
      color: var(--text);
      background:
        radial-gradient(circle at 18% 20%, rgba(10, 132, 255, 0.28), transparent 45%),
        radial-gradient(circle at 82% 25%, rgba(191, 90, 242, 0.26), transparent 45%),
        radial-gradient(circle at 50% 85%, rgba(48, 209, 88, 0.14), transparent 50%),
        #0b0c10;
      display: flex;
      align-items: center;
      justify-content: center;
      padding: 24px 14px;
    }

    .window {
      width: 100%;
      max-width: 820px;
      background: rgba(28, 28, 30, var(--glass-alpha));
      backdrop-filter: blur(28px) saturate(160%);
      -webkit-backdrop-filter: blur(28px) saturate(160%);
      border: 1px solid var(--border);
      border-radius: 18px;
      box-shadow: 0 28px 80px rgba(0, 0, 0, 0.55);
      overflow: hidden;
    }

    .toolbar {
      background: rgba(36, 36, 38, 0.75);
      border-bottom: 1px solid var(--border);
      padding: 14px 20px 16px;
    }

    .top-row {
      display: flex;
      align-items: center;
      justify-content: space-between;
      margin-bottom: 12px;
      gap: 12px;
    }

    .brand {
      display: flex;
      align-items: center;
      gap: 12px;
      cursor: pointer;
    }

    .dots { display: flex; gap: 7px; }
    .dot { width: 12px; height: 12px; border-radius: 50%; }
    .dot.red { background: #ff5f56; }
    .dot.yellow { background: #ffbd2e; }
    .dot.green { background: #27c93f; }

    .brand h1 { font-size: 1rem; font-weight: 600; letter-spacing: -0.01em; }

    .glass-ctrl {
      display: flex;
      align-items: center;
      gap: 8px;
      font-size: 0.78rem;
      color: var(--muted);
    }
    .glass-ctrl input[type="range"] { width: 82px; accent-color: var(--blue); cursor: pointer; }

    .action-row {
      display: flex;
      gap: 8px;
      flex-wrap: wrap;
    }

    .topic-input {
      flex: 1 1 240px;
      background: rgba(18, 18, 20, 0.78);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 10px 14px;
      color: var(--text);
      font-size: 0.95rem;
      outline: none;
    }
    .topic-input:focus { border-color: var(--blue); }

    .count-input {
      width: 62px;
      background: rgba(18, 18, 20, 0.78);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 10px 8px;
      color: var(--text);
      font-size: 0.95rem;
      text-align: center;
      outline: none;
    }

    .btn {
      border: 1px solid transparent;
      border-radius: 10px;
      padding: 10px 16px;
      font-size: 0.9rem;
      font-weight: 600;
      cursor: pointer;
      color: #fff;
      transition: background 0.15s ease, transform 0.08s ease, opacity 0.15s ease;
    }
    .btn:active { transform: scale(0.98); }
    .btn:disabled { opacity: 0.55; cursor: not-allowed; }
    .btn-blue { background: var(--blue); }
    .btn-blue:hover:not(:disabled) { background: var(--blue-hover); }
    .btn-purple { background: var(--purple); }
    .btn-purple:hover:not(:disabled) { background: var(--purple-hover); }
    .btn-ghost {
      background: rgba(255, 255, 255, 0.06);
      border-color: var(--border);
      color: var(--text);
      font-weight: 500;
    }
    .btn-ghost:hover:not(:disabled) { background: rgba(255, 255, 255, 0.12); }

    .main { padding: 24px; min-height: 430px; }

    .card {
      background: rgba(44, 44, 46, var(--card-alpha));
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 22px;
    }

    .badge {
      display: inline-block;
      font-size: 0.72rem;
      font-weight: 700;
      letter-spacing: 0.04em;
      text-transform: uppercase;
      padding: 4px 10px;
      border-radius: 999px;
      margin-bottom: 10px;
    }
    .badge-blue { background: rgba(10, 132, 255, 0.18); color: #64b5ff; border: 1px solid rgba(10, 132, 255, 0.35); }
    .badge-purple { background: rgba(191, 90, 242, 0.18); color: #de9eff; border: 1px solid rgba(191, 90, 242, 0.35); }

    .muted { color: var(--muted); line-height: 1.55; font-size: 0.95rem; }

    .quick-row { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 10px; }

    .progress-meta {
      display: flex;
      justify-content: space-between;
      font-size: 0.85rem;
      color: var(--muted);
      margin-bottom: 8px;
      font-weight: 600;
    }
    .progress-track {
      height: 5px;
      background: rgba(255, 255, 255, 0.08);
      border-radius: 999px;
      overflow: hidden;
      margin-bottom: 18px;
    }
    .progress-fill {
      height: 100%;
      background: var(--purple);
      transition: width 0.25s ease;
    }

    .question-text { font-size: 1.2rem; font-weight: 600; line-height: 1.45; }

    .options { display: flex; flex-direction: column; gap: 9px; margin-top: 14px; }
    .option-btn {
      width: 100%;
      text-align: left;
      background: rgba(44, 44, 46, var(--card-alpha));
      border: 1px solid var(--border);
      color: var(--text);
      border-radius: 11px;
      padding: 13px 16px;
      font-size: 0.96rem;
      cursor: pointer;
      transition: background 0.15s ease, border-color 0.15s ease;
    }
    .option-btn:hover:not(:disabled) { background: rgba(255, 255, 255, 0.1); }
    .option-btn:disabled { cursor: default; }
    .option-btn.correct { background: rgba(48, 209, 88, 0.16); border-color: var(--green); color: #7ef29a; }
    .option-btn.wrong { background: rgba(255, 69, 58, 0.16); border-color: var(--red); color: #ff8a82; }
    .option-btn.dim { opacity: 0.5; }

    .explanation-box {
      margin-top: 16px;
      background: rgba(16, 18, 22, 0.72);
      border: 1px solid rgba(10, 132, 255, 0.5);
      border-radius: 13px;
      padding: 18px;
    }
    .exp-header {
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 10px;
      flex-wrap: wrap;
    }
    .source-link { color: #64b5ff; font-size: 0.85rem; font-weight: 600; text-decoration: none; }
    .source-link:hover { text-decoration: underline; }
    .exp-body { margin-top: 8px; line-height: 1.65; color: #e2e4e9; font-size: 0.95rem; white-space: pre-line; }

    .center-box {
      display: flex;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      text-align: center;
      min-height: 360px;
      gap: 10px;
    }

    .spinner {
      width: 28px;
      height: 28px;
      border: 3px solid rgba(255, 255, 255, 0.14);
      border-top-color: var(--blue);
      border-radius: 50%;
      animation: spin 0.8s linear infinite;
    }
    @keyframes spin { to { transform: rotate(360deg); } }

    .error-banner {
      background: rgba(255, 69, 58, 0.15);
      border: 1px solid rgba(255, 69, 58, 0.5);
      color: #ffb3ae;
      padding: 12px 16px;
      border-radius: 10px;
      margin-bottom: 14px;
      font-size: 0.9rem;
    }

    .full-width { width: 100%; margin-top: 14px; }
  </style>
</head>
<body>
  <div class="window">
    <div class="toolbar">
      <div class="top-row">
        <div class="brand" onclick="renderWelcome()">
          <div class="dots">
            <span class="dot red"></span>
            <span class="dot yellow"></span>
            <span class="dot green"></span>
          </div>
          <h1>QuizScraper AI</h1>
        </div>
        <div class="glass-ctrl">
          <span>Glass</span>
          <input id="glassSlider" type="range" min="0.45" max="0.96" step="0.01" value="0.72" />
        </div>
      </div>

      <div class="action-row">
        <input id="topicInput" class="topic-input" type="text" placeholder="Enter any topic (e.g., Black Holes, Photosynthesis, Python)..." />
        <button id="searchBtn" class="btn btn-blue" onclick="startSearch()">Search</button>
        <input id="countInput" class="count-input" type="number" min="1" max="10" value="3" title="Number of questions" />
        <button id="quizBtn" class="btn btn-purple" onclick="startQuiz()">Generate Quiz</button>
      </div>
    </div>

    <div id="main" class="main"></div>
  </div>

  <script>
    const state = {
      topic: "",
      model: "",
      questions: [],
      idx: 0,
      score: 0,
      answered: false,
    };

    const mainEl = document.getElementById("main");
    const topicInput = document.getElementById("topicInput");
    const countInput = document.getElementById("countInput");
    const searchBtn = document.getElementById("searchBtn");
    const quizBtn = document.getElementById("quizBtn");

    document.getElementById("glassSlider").addEventListener("input", (e) => {
      document.documentElement.style.setProperty("--glass-alpha", e.target.value);
    });

    topicInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter") startSearch();
    });

    function escapeHtml(str) {
      return String(str)
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;");
    }

    function setBusy(busy) {
      searchBtn.disabled = busy;
      quizBtn.disabled = busy;
    }

    function renderLoading(msg) {
      mainEl.innerHTML = `
        <div class="center-box">
          <div class="spinner"></div>
          <div style="font-weight:600; font-size:1.05rem;">${escapeHtml(msg)}</div>
          <div class="muted">Please wait...</div>
        </div>
      `;
    }

    function renderWelcome(errorMsg = "") {
      const quick = ["Black Holes", "Photosynthesis", "Roman Empire", "Neural Networks"];
      mainEl.innerHTML = `
        ${errorMsg ? `<div class="error-banner">${escapeHtml(errorMsg)}</div>` : ""}
        <div class="card">
          <h2 style="font-size:1.45rem; margin-bottom:8px;">Search or Quiz Any Topic</h2>
          <p class="muted" style="margin-bottom:16px;">
            Type any topic above and pick a mode: scrape a direct Wikipedia explanation with
            <strong>Search</strong>, or generate AI multiple-choice questions backed by live
            web-scraped explanations with <strong>Generate Quiz</strong>.
          </p>
          <div style="display:flex; gap:8px; flex-wrap:wrap; margin-bottom:20px;">
            <span class="badge badge-blue">Search · Live Wikipedia Scraper (No AI)</span>
            <span class="badge badge-purple">Generate Quiz · AI Questions + Scraped Explanations</span>
          </div>
          <div style="font-size:0.85rem; font-weight:600; color:var(--muted);">Quick Topics (Click to Search)</div>
          <div class="quick-row">
            ${quick.map(t => `<button class="btn btn-ghost" onclick="startSearch('${t}')">${t}</button>`).join("")}
          </div>
        </div>
      `;
    }

    async function startSearch(quickTopic = null) {
      if (quickTopic) topicInput.value = quickTopic;
      const query = topicInput.value.trim();
      if (!query) return renderWelcome("Enter a topic in the top bar to search.");

      setBusy(true);
      renderLoading(`Scraping Wikipedia for "${query}"...`);
      try {
        const res = await fetch("/api/search", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ query, paragraphs: 4 }),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || "Search failed.");

        mainEl.innerHTML = `
          <div class="card" style="border-color: rgba(10,132,255,0.45);">
            <div class="exp-header">
              <span class="badge badge-blue">Web-Scraped Explanation</span>
              <a class="source-link" href="${escapeHtml(data.source_url)}" target="_blank" rel="noopener">Open on Wikipedia ↗</a>
            </div>
            <h2 style="font-size:1.5rem; margin:4px 0 12px;">${escapeHtml(data.title)}</h2>
            <div class="exp-body">${escapeHtml(data.explanation)}</div>
          </div>
          <button class="btn btn-purple full-width" onclick="startQuiz(${JSON.stringify(data.title)})">
            Generate Quiz on "${escapeHtml(data.title)}" →
          </button>
        `;
      } catch (err) {
        renderWelcome(err.message);
      } finally {
        setBusy(false);
      }
    }

    async function startQuiz(quickTopic = null) {
      if (quickTopic) topicInput.value = quickTopic;
      const topic = topicInput.value.trim();
      const count = Math.min(10, Math.max(1, parseInt(countInput.value, 10) || 3));
      if (!topic) return renderWelcome("Enter a topic in the top bar to generate a quiz.");

      setBusy(true);
      renderLoading(`AI is generating ${count} questions on "${topic}"...`);
      try {
        const res = await fetch("/api/quiz", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ topic, count }),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || "Failed to generate quiz.");

        state.topic = data.topic;
        state.model = data.model;
        state.questions = data.questions;
        state.idx = 0;
        state.score = 0;
        renderQuestion();
      } catch (err) {
        renderWelcome(err.message);
      } finally {
        setBusy(false);
      }
    }

    function renderQuestion() {
      state.answered = false;
      const q = state.questions[state.idx];
      const total = state.questions.length;
      const pct = Math.round((state.idx / total) * 100);

      mainEl.innerHTML = `
        <div class="progress-meta">
          <span>${escapeHtml(state.topic)} · Question ${state.idx + 1} of ${total}</span>
          <span style="color:#64b5ff;">Score: ${state.score}/${total}</span>
        </div>
        <div class="progress-track"><div class="progress-fill" style="width:${pct}%"></div></div>

        <div class="card">
          <span class="badge badge-purple">AI-Generated Question · ${escapeHtml(state.model)}</span>
          <div class="question-text">${escapeHtml(q.question)}</div>
        </div>

        <div class="options" id="optionsBox">
          ${q.options.map(opt => {
            const letter = opt.trim()[0].toUpperCase();
            return `<button class="option-btn" data-letter="${letter}" onclick="handleAnswer('${letter}')">${escapeHtml(opt)}</button>`;
          }).join("")}
        </div>

        <div id="expSlot"></div>
      `;
    }

    async function handleAnswer(selectedLetter) {
      if (state.answered) return;
      state.answered = true;

      const q = state.questions[state.idx];
      const correct = q.correct_letter.trim().toUpperCase();
      if (selectedLetter === correct) state.score += 1;

      document.querySelectorAll(".option-btn").forEach(btn => {
        btn.disabled = true;
        const l = btn.dataset.letter;
        if (l === correct) btn.classList.add("correct");
        else if (l === selectedLetter) btn.classList.add("wrong");
        else btn.classList.add("dim");
      });

      const expSlot = document.getElementById("expSlot");
      expSlot.innerHTML = `<div class="muted" style="margin-top:14px; color:#64b5ff;">Scraping Wikipedia for "${escapeHtml(q.scrape_keyword)}"...</div>`;

      try {
        const res = await fetch("/api/search", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ query: q.scrape_keyword, paragraphs: 2 }),
        });
        const data = await res.json();
        const isLast = state.idx + 1 >= state.questions.length;

        expSlot.innerHTML = `
          <div class="explanation-box">
            <div class="exp-header">
              <span class="badge badge-blue" style="margin:0;">Web-Scraped Explanation · ${escapeHtml(data.title)}</span>
              <a class="source-link" href="${escapeHtml(data.source_url)}" target="_blank" rel="noopener">Wikipedia ↗</a>
            </div>
            <div class="exp-body">${escapeHtml(data.explanation)}</div>
          </div>
          <button class="btn btn-blue full-width" onclick="nextStep()">
            ${isLast ? "View Final Score" : "Next Question →"}
          </button>
        `;
      } catch (err) {
        expSlot.innerHTML = `<div class="error-banner" style="margin-top:14px;">${escapeHtml(err.message)}</div>`;
      }
    }

    function nextStep() {
      if (state.idx + 1 >= state.questions.length) {
        renderSummary();
      } else {
        state.idx += 1;
        renderQuestion();
      }
    }

    function renderSummary() {
      const total = state.questions.length;
      const pct = total ? Math.round((state.score / total) * 100) : 0;
      mainEl.innerHTML = `
        <div class="card center-box">
          <span class="badge badge-purple">Quiz Complete</span>
          <h2 style="font-size:1.5rem;">${escapeHtml(state.topic)}</h2>
          <div style="font-size:2.6rem; font-weight:700; color:#64b5ff; margin:6px 0 14px;">
            ${state.score} / ${total} (${pct}%)
          </div>
          <button class="btn btn-blue" onclick="renderWelcome()">Back to Home</button>
        </div>
      `;
    }

    renderWelcome();
  </script>
</body>
</html>
"""


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=PORT, debug=False)
