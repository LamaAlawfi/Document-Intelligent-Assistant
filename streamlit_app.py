import os
import re
import json
import time
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import streamlit as st
import pdfplumber
from docx import Document
from pptx import Presentation
import pandas as pd

from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI


# =========================================================
# Models (Pydantic)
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
# Helpers
# =========================================================
def build_llm(model_name: str, temperature: float) -> Optional[Any]:
    key = os.getenv("OPENAI_API_KEY", "").strip()
    if not key:
        return None
    return ChatOpenAI(model=model_name, temperature=temperature)


def safe_invoke(llm: Any, prompt: str) -> str:
    try:
        return llm.invoke(prompt).content
    except Exception as e:
        msg = str(e).lower()
        if "429" in msg or "rate" in msg or "quota" in msg or "insufficient_quota" in msg:
            raise RuntimeError("LLM_UNAVAILABLE") from e
        raise


def local_clean_text(text: str) -> str:
    lines = [ln.strip() for ln in text.splitlines()]
    lines = [ln for ln in lines if ln]
    cleaned = "\n".join(" ".join(ln.split()) for ln in lines)

    seen = set()
    out = []
    for ln in cleaned.splitlines():
        key = ln.lower()
        if len(key) > 35 and key in seen:
            continue
        seen.add(key)
        out.append(ln)
    return "\n".join(out).strip()


def pick_lines(lines: List[str], keys: List[str], limit: int) -> List[str]:
    found = []
    for ln in lines:
        low = ln.lower()
        if any(k in low for k in keys):
            found.append(ln)

    seen = set()
    uniq = []
    for x in found:
        k = x.lower()
        if k in seen:
            continue
        seen.add(k)
        uniq.append(x)

    return uniq[:limit]


def offline_extract(clean_text: str) -> ExtractedInsights:
    lines = clean_text.splitlines()
    title_guess = lines[0] if lines else "Not mentioned"

    doc_type = "Assignment" if any(
        ("assignment" in ln.lower() or "task" in ln.lower())
        for ln in lines[:80]
    ) else "Document"

    date_pattern = re.compile(
        r"\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\s+\d{1,2}(?:,\s*\d{4})?\b"
        r"|\b\d{4}-\d{2}-\d{2}\b|\b\d{1,2}/\d{1,2}/\d{2,4}\b",
        re.IGNORECASE
    )
    dates = []
    for ln in lines:
        dates += date_pattern.findall(ln)
    dates = sorted(set(dates))[:15]

    methods_models = pick_lines(
        lines,
        ["bert", "distilbert", "svm", "random forest", "logistic", "tf-idf", "naive bayes",
         "transformer", "llm", "gpt", "openai"],
        12
    )
    metrics_numbers = pick_lines(lines, ["accuracy", "precision", "recall", "f1", "auc", "mcc", "%"], 12)
    tasks = pick_lines(lines, ["task", "objective", "goal", "required", "must", "please", "you should"], 12)
    deliverables = pick_lines(lines, ["submit", "deliver", "report", "presentation", "file", "pdf", "notebook"], 10)

    summary = ["Offline summary generated from structural cues; enable OpenAI for deeper analysis."]
    key_points = [kp for kp in (lines[1:8] if len(lines) > 8 else lines[:6]) if kp.strip()][:10]
    entities = pick_lines(lines, ["dr.", "prof", "university", "openai", "chatgpt"], 10)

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
            "What is the required final submission format (PDF/Notebook/etc.)?",
            "Which evaluation metric should be prioritized (F1 vs accuracy)?",
        ],
    )


# =========================================================
# File Loader for Streamlit (bytes)
# =========================================================
def load_text_from_upload(filename: str, file_bytes: bytes) -> str:
    ext = Path(filename).suffix.lower()
    bio = BytesIO(file_bytes)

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
        return file_bytes.decode("utf-8", errors="ignore").strip()
    except Exception:
        return str(file_bytes)


# =========================================================
# Prompts (IMPORTANT: escape JSON braces!)
# =========================================================
EXTRACT_PROMPT = """
You are a senior document analysis agent.

Return ONLY valid JSON matching this schema:
{{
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
  "action_items": [{{"who": string, "what": string, "deadline": string}}],
  "questions_to_confirm": [string]
}}

Rules:
- Be concise and professional.
- Preserve important numbers exactly.
- If missing, use "Not mentioned" or empty arrays.
- Do NOT invent details.

DOCUMENT:
{document}
"""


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


def run_extraction(clean_text: str, model_name: str, temperature: float, max_extract_chars: int) -> Tuple[str, ExtractedInsights, Dict[str, Any]]:
    llm = build_llm(model_name, temperature)
    if llm is None:
        return "offline", offline_extract(clean_text), {}

    doc = clean_text[:max_extract_chars]
    prompt = EXTRACT_PROMPT.format(document=doc)

    try:
        raw = safe_invoke(llm, prompt)
    except RuntimeError:
        return "offline", offline_extract(clean_text), {}

    # Parse JSON robustly
    try:
        data = json.loads(raw)
        insights = ExtractedInsights.model_validate(data)
        return "openai", insights, data
    except Exception:
        m = re.search(r"\{.*\}", raw, re.S)
        if m:
            try:
                data = json.loads(m.group(0))
                insights = ExtractedInsights.model_validate(data)
                return "openai", insights, data
            except Exception:
                pass

    return "offline", offline_extract(clean_text), {}


def run_chat(clean_text: str, question: str, model_name: str, temperature: float, max_chat_chars: int) -> str:
    llm = build_llm(model_name, temperature)
    if llm is None:
        return "Offline mode: set OPENAI_API_KEY then retry."

    doc = clean_text[:max_chat_chars]
    prompt = CHAT_PROMPT.format(document=doc, question=question)

    try:
        return safe_invoke(llm, prompt)
    except RuntimeError:
        return "OpenAI temporarily unavailable (rate/quota). Try again."


# =========================================================
# Streamlit UI
# =========================================================
st.set_page_config(page_title="Document Intelligence Assistant", page_icon="📄", layout="wide")

# Minimal CSS for a cleaner professional look
st.markdown(
    """
    <style>
      .block-container { padding-top: 2.0rem; }
      .stTabs [data-baseweb="tab-list"] button { font-size: 0.95rem; }
      .small-muted { color: #6b7280; font-size: 0.9rem; }
    </style>
    """,
    unsafe_allow_html=True
)

st.title("📄 Document Intelligence Assistant")
st.markdown('<div class="small-muted">Upload → Extract structured insights → Ask grounded questions</div>', unsafe_allow_html=True)

# Sidebar controls (no API key input here)
with st.sidebar:
    st.subheader("Controls")
    model_name = st.selectbox("Model", ["gpt-4o-mini", "gpt-4o", "gpt-4.1-mini"], index=0)
    temperature = st.slider("Temperature", 0.0, 1.0, 0.2, 0.05)
    max_extract_chars = st.number_input("Max extract chars", min_value=5000, max_value=120000, value=45000, step=1000)
    max_chat_chars = st.number_input("Max chat chars", min_value=2000, max_value=120000, value=24000, step=1000)
    st.divider()
    if st.button("Clear Q&A history", use_container_width=True):
        st.session_state.chat = []

# init session
if "clean_text" not in st.session_state:
    st.session_state.clean_text = ""
if "raw_text" not in st.session_state:
    st.session_state.raw_text = ""
if "insights" not in st.session_state:
    st.session_state.insights = None
if "provider" not in st.session_state:
    st.session_state.provider = ""
if "json_data" not in st.session_state:
    st.session_state.json_data = {}
if "chat" not in st.session_state:
    st.session_state.chat = []  # list of dicts: {"role": "user"/"assistant", "content": "..."}

# Centered upload
st.markdown("---")
up = st.file_uploader(
    "Upload a document",
    type=["pdf", "docx", "pptx", "txt", "md", "csv", "xlsx", "xls"],
    accept_multiple_files=False
)

colA, colB = st.columns([1, 1])
with colA:
    analyze = st.button("Analyze document", type="primary", use_container_width=True, disabled=(up is None))
with colB:
    clear_doc = st.button("Clear document", use_container_width=True)

if clear_doc:
    st.session_state.clean_text = ""
    st.session_state.raw_text = ""
    st.session_state.insights = None
    st.session_state.provider = ""
    st.session_state.json_data = {}
    st.session_state.chat = []
    st.rerun()

if analyze and up is not None:
    t0 = time.time()
    raw_text = load_text_from_upload(up.name, up.getvalue())
    clean_text = local_clean_text(raw_text)

    provider, insights, json_data = run_extraction(
        clean_text=clean_text,
        model_name=model_name,
        temperature=temperature,
        max_extract_chars=int(max_extract_chars),
    )

    st.session_state.raw_text = raw_text
    st.session_state.clean_text = clean_text
    st.session_state.insights = insights
    st.session_state.provider = provider
    st.session_state.json_data = json_data

    # Save extracted.json locally (optional)
    try:
        with open("extracted.json", "w", encoding="utf-8") as f:
            json.dump(insights.model_dump(), f, ensure_ascii=False, indent=2)
    except Exception:
        pass

    st.success(f"Provider: {provider}  |  Done in {time.time()-t0:.2f}s")

# Tabs
tabs = st.tabs(["Overview", "Key Findings", "Extracted JSON", "Q&A", "Clean Text"])

insights: Optional[ExtractedInsights] = st.session_state.insights

with tabs[0]:
    if not insights:
        st.info("Upload a file and click **Analyze document**.")
    else:
        left, right = st.columns([2, 1])
        with left:
            st.subheader("Title / Topic")
            st.write(insights.title_or_topic or "Not mentioned")
            st.subheader("Document type (guess)")
            st.write(insights.doc_type_guess or "Not mentioned")
        with right:
            st.subheader("Provider")
            st.write(st.session_state.provider)

        st.divider()
        st.subheader("Executive Summary")
        if insights.executive_summary:
            for x in insights.executive_summary:
                st.write(f"- {x}")
        else:
            st.write("- Not mentioned")

with tabs[1]:
    if not insights:
        st.info("No insights yet.")
    else:
        st.subheader("Key Points")
        if insights.key_points:
            for x in insights.key_points:
                st.write(f"- {x}")
        else:
            st.write("- Not mentioned")

        st.divider()
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Tasks / Requirements")
            if insights.tasks_requirements:
                for x in insights.tasks_requirements:
                    st.write(f"- {x}")
            else:
                st.write("- Not mentioned")

            st.subheader("Deliverables")
            if insights.deliverables:
                for x in insights.deliverables:
                    st.write(f"- {x}")
            else:
                st.write("- Not mentioned")

        with c2:
            st.subheader("Methods / Models")
            if insights.methods_models:
                for x in insights.methods_models:
                    st.write(f"- {x}")
            else:
                st.write("- Not mentioned")

            st.subheader("Metrics / Numbers")
            if insights.metrics_numbers:
                for x in insights.metrics_numbers:
                    st.write(f"- {x}")
            else:
                st.write("- Not mentioned")

with tabs[2]:
    if not insights:
        st.info("No JSON yet.")
    else:
        st.subheader("Extracted JSON")
        st.json(insights.model_dump())

with tabs[3]:
    if not st.session_state.clean_text:
        st.info("Analyze a document first.")
    else:
        st.subheader("Grounded Q&A")

        # show chat history
        for m in st.session_state.chat:
            with st.chat_message(m["role"]):
                st.write(m["content"])

        # input
        user_q = st.chat_input("Ask a question about the uploaded document…")
        if user_q:
            st.session_state.chat.append({"role": "user", "content": user_q})
            with st.chat_message("user"):
                st.write(user_q)

            ans = run_chat(
                clean_text=st.session_state.clean_text,
                question=user_q,
                model_name=model_name,
                temperature=temperature,
                max_chat_chars=int(max_chat_chars),
            )
            st.session_state.chat.append({"role": "assistant", "content": ans})
            with st.chat_message("assistant"):
                st.write(ans)

with tabs[4]:
    if not st.session_state.clean_text:
        st.info("No clean text yet.")
    else:
        st.subheader("Cleaned document text")
        st.text_area("Clean text", st.session_state.clean_text, height=450)