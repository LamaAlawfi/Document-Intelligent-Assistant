# Document Intelligence Assistant

A Streamlit-based **Document Intelligence Application** that enables users to upload documents, extract structured insights, and ask grounded questions strictly based on the document content.

The system supports **online LLM processing (OpenAI)** with a **local offline fallback**, making it suitable for academic projects, demos, and controlled environments.

---

## Key Features

- Supports **PDF, DOCX, PPTX, XLSX, CSV, TXT, MD**
- Local text extraction and cleaning
- Structured insight extraction (JSON)
- Grounded Q&A (answers are generated only from document content)
- Question history is preserved during the session
- Interactive **Streamlit** user interface
- Automatic offline fallback when LLM access is unavailable

---

## System Architecture

The application is implemented as a **multi-stage pipeline**:

1. **File Loader**  
   Loads documents in multiple formats.

2. **Ingestion Agent**  
   Cleans, normalizes, and prepares text locally.

3. **Extraction Agent**  
   Produces structured insights (summary, key points, tasks, entities) in JSON format.

4. **Q&A Agent**  
   Answers user questions grounded strictly in the uploaded document and maintains question history.

5. **UI Layer**  
   Streamlit interface used for interaction and demonstrations.

---

## Project Structure

```text
Document-Intelligent-Assistant/
│
├── streamlit_app.py          # Streamlit UI
├── doc_assistant_core.py     # Core extraction and Q&A logic
├── Multi_Agent_Assistent.py  # Agent-based pipeline logic
├── requirements.txt          # Python dependencies
├── README.md                 # Project documentation


How to Run

1.⁠ ⁠Install dependencies
pip install -r requirements.txt

2.⁠ ⁠Set OpenAI API key (for online mode)

macOS / Linux
 export OPENAI_API_KEY="your_api_key_here"

 Windows (PowerShell)
 setx OPENAI_API_KEY "your_api_key_here"

 3.⁠ ⁠Run the Streamlit application
 streamlit run streamlit_app.py
 
 The app will open in your browser at:
 http://localhost:8501
