import os
import re
import json
import time
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional

import pdfplumber
from docx import Document
from pptx import Presentation
import pandas as pd

from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI


# =========================================================
# Settings
# =========================================================
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
TEMPERATURE = 0.2

# For safety: keep prompts reasonably sized
MAX_EXTRACT_CHARS = 45000
MAX_CHAT_CHARS = 24000


# =========================================================
# Output schema (GitHub WOW: structured + readable)
# =========================================================
class ActionItem(BaseModel):
    who: str = Field(default="Not mentioned")
    what: str = Field(default="Not mentioned")
    deadline: str = Field(default="Not mentioned")


class ExtractedInsights(BaseModel):
    title_or_topic: str = "Not mentioned"
    doc_type_guess: str = "Not mentioned"

    executive_summary: List[str] = Field(default_factory=list)
    key_points: List[str] = Field(default_factory=list)

    tasks_requirements: List[str] = Field(default_factory=list)
    deliverables: List[str] = Field(default_factory=list)

    entities: List[str] = Field(default_factory=list)
    dates_deadlines: List[str] = Field(default_factory=list)

    methods_models: List[str] = Field(default_factory=list)
    metrics_numbers: List[str] = Field(default_factory=list)

    action_items: List[ActionItem] = Field(default_factory=list)
    questions_to_confirm: List[str] = Field(default_factory=list)

    def to_pretty_text(self) -> str:
        def bullets(items: List[str], empty="Not mentioned") -> str:
            if not items:
                return f"- {empty}"
            return "\n".join(f"- {x}" for x in items)

        if self.action_items:
            ai_txt = "\n".join(f"- {a.who} — {a.what} — {a.deadline}" for a in self.action_items)
        else:
            ai_txt = "- Not mentioned"

        return f"""1) Executive Summary
{bullets(self.executive_summary)}

2) Key Points
{bullets(self.key_points)}

3) Tasks / Requirements
{bullets(self.tasks_requirements)}

4) Deliverables / What to Submit
{bullets(self.deliverables)}

5) Entities (People/Orgs/Tools)
{bullets(self.entities)}

6) Dates / Deadlines
{bullets(self.dates_deadlines)}

7) Methods / Models
{bullets(self.methods_models)}

8) Metrics / Numbers
{bullets(self.metrics_numbers)}

9) Action Items (who — what — deadline)
{ai_txt}

10) Questions to Confirm
{bullets(self.questions_to_confirm)}
"""


# =========================================================
# Agent 0: LLM builder (OpenAI only)
# =========================================================
def build_llm() -> Optional[Any]:
    key = os.getenv("OPENAI_API_KEY", "").strip()
    if not key:
        return None
    return ChatOpenAI(model=OPENAI_MODEL, temperature=TEMPERATURE)


def safe_invoke(llm: Any, prompt: str) -> str:
    """
    If OpenAI is temporarily unavailable (rate/quota), raise so we fallback offline.
    """
    try:
        return llm.invoke(prompt).content
    except Exception as e:
        msg = str(e).lower()
        if "429" in msg or "rate" in msg or "quota" in msg or "insufficient_quota" in msg:
            raise RuntimeError("LLM_UNAVAILABLE") from e
        raise


# =========================================================
# Agent 1: File Loader (PDF/DOCX/PPTX/CSV/XLSX/TXT/MD)
# =========================================================
def load_text_from_path(path: str) -> str:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"File not found: {path}")

    ext = p.suffix.lower()
    data = p.read_bytes()
    bio = BytesIO(data)

    if ext == ".pdf":
        parts = []
        with pdfplumber.open(bio) as pdf:
            for page in pdf.pages:
                t = page.extract_text() or ""
                if t.strip():
                    parts.append(t)
        return "\n".join(parts).strip()

    if ext == ".docx":
        doc = Document(bio)
        return "\n".join(par.text for par in doc.paragraphs if par.text.strip()).strip()

    if ext == ".pptx":
        prs = Presentation(bio)
        out = []
        for i, slide in enumerate(prs.slides, start=1):
            chunk = []
            for shape in slide.shapes:
                if hasattr(shape, "text") and shape.text.strip():
                    chunk.append(shape.text.strip())
            if chunk:
                out.append(f"[Slide {i}]\n" + "\n".join(chunk))
        return "\n\n".join(out).strip()

    if ext == ".csv":
        df = pd.read_csv(bio)
        return df.to_string(index=False)

    if ext in (".xlsx", ".xls"):
        xls = pd.ExcelFile(bio)
        sheets = []
        for s in xls.sheet_names:
            df = pd.read_excel(bio, sheet_name=s)
            sheets.append(f"[Sheet: {s}]\n{df.to_string(index=False)}")
        return "\n\n".join(sheets).strip()

    # txt/md fallback
    try:
        return data.decode("utf-8", errors="ignore").strip()
    except Exception:
        return str(data)


# =========================================================
# Agent 2: Ingestion Agent (local cleaning, no API)
# =========================================================
def local_clean_text(text: str) -> str:
    lines = [ln.strip() for ln in text.splitlines()]
    lines = [ln for ln in lines if ln]
    cleaned = "\n".join(" ".join(ln.split()) for ln in lines)

    # de-duplicate repeated lines (common in PDF extraction)
    seen = set()
    out = []
    for ln in cleaned.splitlines():
        key = ln.lower()
        if len(key) > 35 and key in seen:
            continue
        seen.add(key)
        out.append(ln)
    return "\n".join(out).strip()


# =========================================================
# Agent 3A: Offline extraction (strong heuristic fallback)
# =========================================================
def offline_extract(clean_text: str) -> ExtractedInsights:
    lines = clean_text.splitlines()
    title_guess = lines[0] if lines else "Not mentioned"

    doc_type = "Assignment" if any("assignment" in ln.lower() or "task" in ln.lower() for ln in lines[:80]) else "Document"

    date_pattern = re.compile(
        r"\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\s+\d{1,2}(?:,\s*\d{4})?\b"
        r"|\b\d{4}-\d{2}-\d{2}\b|\b\d{1,2}/\d{1,2}/\d{2,4}\b",
        re.IGNORECASE
    )
    dates = []
    for ln in lines:
        dates += date_pattern.findall(ln)
    dates = sorted(set(dates))[:15]

    # methods/models keywords
    methods_models = pick_lines(
        lines,
        ["bert", "distilbert", "svm", "random forest", "logistic", "tf-idf", "naive bayes", "transformer", "llm", "gpt"],
        12
    )

    # metrics keywords
    metrics_numbers = pick_lines(
        lines,
        ["accuracy", "precision", "recall", "f1", "roc", "auc", "mcc", "rmse", "mae", "r2", "correlation"],
        12
    )

    # tasks/requirements/deliverables cues
    tasks = pick_lines(lines, ["task", "objective", "goal", "required", "must", "please", "you should"], 12)
    deliverables = pick_lines(lines, ["submit", "deliver", "report", "presentation", "screenshots", "file", "pdf", "powerbi", "notebook"], 10)

    # simple summary
    summary = []
    low_all = clean_text.lower()
    if "fake news" in low_all:
        summary.append("Document discusses fake news detection and compares classical ML vs transformer approaches.")
    if "diabetes" in low_all:
        summary.append("Document focuses on supervised ML for diabetes prediction with EDA and model evaluation.")
    if any("powerbi" in ln.lower() for ln in lines):
        summary.append("Mentions PowerBI-based data exploration and visualization.")
    if not summary:
        summary = ["Offline summary generated from structural cues; enable OpenAI for deeper analysis."]

    key_points = (lines[1:8] if len(lines) > 8 else lines[:6])
    key_points = [kp for kp in key_points if kp.strip()][:10]

    entities = pick_lines(lines, ["dr.", "prof", "university", "openai", "chatgpt", "gpt"], 10)

    return ExtractedInsights(
        title_or_topic=title_guess,
        doc_type_guess=doc_type,
        executive_summary=summary,
        key_points=key_points,
        tasks_requirements=tasks,
        deliverables=deliverables,
        entities=entities,
        dates_deadlines=dates,
        methods_models=methods_models,
        metrics_numbers=metrics_numbers,
        action_items=[],
        questions_to_confirm=[
            "What is the required final submission format (PDF/Notebook/PowerBI file)?",
            "Which evaluation metric should be prioritized (F1 vs accuracy)?",
            "Are screenshots required for every step?"
        ]
    )


def pick_lines(lines: List[str], keys: List[str], limit: int) -> List[str]:
    found = []
    for ln in lines:
        low = ln.lower()
        if any(k in low for k in keys):
            found.append(ln)

    # unique preserve order
    seen = set()
    uniq = []
    for x in found:
        k = x.lower()
        if k in seen:
            continue
        seen.add(k)
        uniq.append(x)

    return uniq[:limit]


# =========================================================
# Agent 3B: Online extraction (OpenAI → JSON only)
# =========================================================
EXTRACT_PROMPT = """
You are a senior document analysis agent.

Return ONLY valid JSON matching this schema:
{
  "title_or_topic": string,
  "doc_type_guess": string,
  "executive_summary": [string],
  "key_points": [string],
  "tasks_requirements": [string],
  "deliverables": [string],
  "entities": [string],
  "dates_deadlines": [string],
  "methods_models": [string],
  "metrics_numbers": [string],
  "action_items": [{"who": string, "what": string, "deadline": string}],
  "questions_to_confirm": [string]
}

Rules:
- Be concise and professional.
- Preserve important numbers exactly (accuracy, F1, AUC, percentages, dates).
- If missing, use "Not mentioned" or empty arrays.
- Do NOT invent details.
- If this is an assignment/report: explicitly capture tasks + deliverables.

DOCUMENT:
{document}
"""


def run_extraction(clean_text: str) -> Dict[str, Any]:
    llm = build_llm()
    if llm is None:
        return {"provider": "offline", "insights": offline_extract(clean_text)}

    doc = clean_text[:MAX_EXTRACT_CHARS]
    # ✅ FIX: avoid .format() because prompt contains JSON braces
    prompt = EXTRACT_PROMPT.replace("{document}", doc)

    try:
        raw = safe_invoke(llm, prompt)
    except RuntimeError:
        return {"provider": "offline", "insights": offline_extract(clean_text)}

    # Parse JSON robustly
    try:
        data = json.loads(raw)
        insights = ExtractedInsights.model_validate(data)
        return {"provider": "openai", "insights": insights}
    except Exception:
        # salvage JSON block if extra text returned
        m = re.search(r"\{.*\}", raw, re.S)
        if m:
            try:
                data = json.loads(m.group(0))
                insights = ExtractedInsights.model_validate(data)
                return {"provider": "openai", "insights": insights}
            except Exception:
                pass
        return {"provider": "offline", "insights": offline_extract(clean_text)}


# =========================================================
# Agent 4: Chat (grounded Q&A)
# =========================================================
CHAT_PROMPT = """
You are a grounded document Q&A agent.

Rules:
- Answer ONLY using the document content.
- If not in the document, say: "Not sure based on the document."
- Keep answers short and professional.

DOCUMENT:
{document}

QUESTION:
{question}
"""


def run_chat(clean_text: str, question: str) -> str:
    llm = build_llm()
    if llm is None:
        return "Offline mode: Ask about summary, tasks, deliverables, methods, metrics, dates."

    doc = clean_text[:MAX_CHAT_CHARS]
    # ✅ FIX: avoid .format() for safety
    prompt = CHAT_PROMPT.replace("{document}", doc).replace("{question}", question)

    try:
        return safe_invoke(llm, prompt)
    except RuntimeError:
        return "OpenAI is temporarily unavailable. Ask offline-friendly questions or try again."


# =========================================================
# CLI (demo)
# =========================================================
def main():
    print("\n🚀 Multi-Agent Document Assistant (OpenAI + Offline Fallback)")
    print("Supported files: PDF / DOCX / PPTX / XLSX / CSV / TXT / MD\n")

    file_path = input("Enter file path: ").strip().strip('"').strip("'")
    if not file_path:
        print("No file provided. Exiting.")
        return

    t0 = time.time()
    raw_text = load_text_from_path(file_path)
    t_load = time.time() - t0

    print("\n✅ Step 1/3: File loaded → Local cleaning (no API)...")
    t1 = time.time()
    clean_text = local_clean_text(raw_text)
    t_clean = time.time() - t1

    print("\n✅ Step 2/3: Extraction (OpenAI if available, else strong offline)...")
    t2 = time.time()
    result = run_extraction(clean_text)
    t_extract = time.time() - t2

    provider = result["provider"]
    insights: ExtractedInsights = result["insights"]

    print("\n==============================")
    print("📌 Extracted Document Insights")
    print("==============================\n")
    print(insights.to_pretty_text())

    # Save JSON output (GitHub wow)
    out_json = "extracted.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(insights.model_dump(), f, ensure_ascii=False, indent=2)

    print("\n==============================")
    print("⏱️ Agent Timings")
    print("==============================")
    print(f"- Provider: {provider}")
    print(f"- File Loader: {t_load:.2f}s")
    print(f"- Ingestion Agent (local): {t_clean:.2f}s")
    print(f"- Extraction Agent: {t_extract:.2f}s")
    print(f"\n✅ Saved structured output: {out_json}")

    print("\n==============================")
    print("💬 Chat Mode (type 'exit' to stop)")
    print("==============================")

    while True:
        q = input("\nYou: ").strip()
        if q.lower() in ("exit", "quit"):
            print("Goodbye 👋")
            break
        if not q:
            continue
        ans = run_chat(clean_text, q)
        print("\nAssistant:\n", ans)


if __name__ == "__main__":
    main()