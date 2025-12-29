from rag import retrieve_context, ask_gemini
from questions import CRUCIAL_QUESTIONS

def analyze_tender():
    answers = {}

    for q in CRUCIAL_QUESTIONS:
        context = retrieve_context(q)
        answers[q] = ask_gemini(q, context)

    summary_context = retrieve_context("Summarize risks and feasibility")
    summary = ask_gemini(
        "Give an overall feasibility and risk summary.",
        summary_context
    )

    indicator = "GO"
    risk_words = ["penalty", "restrictive", "forfeit", "high risk", "stringent"]

    if any(word in summary.lower() for word in risk_words):
        indicator = "NO-GO"

    return {
        "questions": answers,
        "summary": summary,
        "indicator": indicator
    }
