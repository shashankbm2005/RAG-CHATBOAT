# Test Report — RAG-Based Dataset Chatbot

**Execution Date:** 2026-12-13  
**Environment:** Python 3.11.2 (CPU-only PyTorch, `sentence-transformers==3.4.1`, `faiss-cpu==1.16.1`, `pandas==2.3.3`, `streamlit==1.68.0`, `groq==0.37.1`, `pytest==8.4.2`)  
**Dataset Tested:** `data/college_faq.csv` (25 raw rows, 25 processed records, 0 duplicates, 0 empty rows)  
**Retrieval Configuration:** `model=all-MiniLM-L6-v2` (CPU), `top_k=3`, `similarity_threshold=0.35`  
**Groq API Configuration:** Configured via `.env` (`GROQ_MODEL=openai/gpt-oss-20b`)

---

## 1. Automated Test Suite Summary

Command executed:
```bash
rag-dataset-chatbot/.venv/bin/python -m pytest rag-dataset-chatbot/tests/test_chatbot.py -v
```

**Result:** **18 passed, 0 failed**.

### Issues Found & Fixed During Verification
1. **CSV Quoting Bug (`data/college_faq.csv`):** Initial test run detected `ParserError: Expected 6 fields in line 23, saw 8` caused by unquoted commas inside `FAQ-022` question text. Fixed by wrapping the field in double quotes.
2. **Threshold & Two-Stage Defense Calibration:** Evaluating `"Are students permitted to bring pet dogs or cats into the campus dormitories?"` scored `0.4243` against `FAQ-023` due to shared domain words (`students`, `campus`). Verified live that Stage 2 (strict Groq system prompt) accurately rejects this domain-adjacent unsupported question with `"I could not find this information in the provided dataset."`.
3. **Active Groq Model Update:** Live API verification against Groq revealed `llama-3.1-8b-instant` returned `NotFoundError` on the active account; `client.models.list()` showed `openai/gpt-oss-20b` active. Updated default `GROQ_MODEL` to `openai/gpt-oss-20b` in `.env`, `.env.example`, `src/llm.py`, and `README.md`, then re-verified all live test cases.

---

## 2. Live End-to-End Test Cases (Executed with Real Groq API `openai/gpt-oss-20b`)

| Test Case # | Category | User Question | Expected Result | Actual Result (Observed Live) | Top Match & Score | Pass / Fail |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **TC-01** | Direct factual | *"What are the Central Knowledge Library timings on weekdays?"* | Retrieve `FAQ-012` and state weekday timings strictly from dataset. | `used_llm=True`; answered: *"The Central Knowledge Library is open from **8:00 AM to 10:00 PM on weekdays**."* | `FAQ-012` (`0.7172`) | **Pass** |
| **TC-02** | Admission | *"What is the eligibility criteria for B.Tech admission?"* | Retrieve `FAQ-003` and return exact B.Tech eligibility criteria. | `used_llm=True`; answered with 10+2 PCM, 60% (55% reserved), and JEE Main / State Entrance rank from `FAQ-003`. | `FAQ-003` (`0.8410`) | **Pass** |
| **TC-03** | Courses | *"Which undergraduate engineering courses are available?"* | Retrieve `FAQ-001` in top-K and list the four B.Tech branches. | `used_llm=True`; listed CSE, AI&DS, ECE, and Mechanical Engineering from `FAQ-001`. | `FAQ-013` (`0.5097`), `FAQ-001` (`0.5083`) | **Pass** |
| **TC-04** | Placements | *"What was the highest and average placement package in 2025?"* | Retrieve `FAQ-014` and return INR 28 LPA highest and INR 7.4 LPA average. | `used_llm=True`; answered: *"Highest package: INR 28 LPA / Average package: INR 7.4 LPA"*. | `FAQ-014` (`0.6593`) | **Pass** |
| **TC-05** | Paraphrased | *"Can students from low-income families get financial aid or tuition waivers?"* | Match `FAQ-009` and cite Need-Cum-Merit Grant details. | `used_llm=True`; cited Need-Cum-Merit Grant (up to 40% fee waiver for annual income below INR 4,00,000). | `FAQ-009` (`0.4039`) | **Pass** |
| **TC-06** | Hostel | *"How much is the annual fee for a twin-sharing AC hostel room?"* | Retrieve `FAQ-011` and return INR 1,08,000. | `used_llm=True`; answered: *"The annual fee for a twin-sharing AC hostel room is **INR 1,08,000**."* | `FAQ-011` (`0.6023`) | **Pass** |
| **TC-07** | Fees | *"What is the annual tuition fee for B.Tech and MBA programs?"* | Retrieve `FAQ-007` and return INR 1,45,000 (B.Tech) and INR 1,60,000 (MBA). | `used_llm=True`; listed B.Tech INR 1,45,000/year and MBA INR 1,60,000/year. | `FAQ-007` (`0.7642`) | **Pass** |
| **TC-08** | Unsupported (Stage 1 Gate) | *"What is the dress code for the annual convocation ceremony?"* | Below `0.35` threshold; return exact fallback without calling Groq. | `matched=[]`, `used_llm=False`, `fallback=True`; returned `"I could not find this information in the provided dataset."` | `NONE` (`0.2970`) | **Pass** |
| **TC-08B** | Unsupported (Stage 2 Gate) | *"Are students permitted to bring pet dogs or cats into the campus dormitories?"* | Passes retrieval (`0.4243`), then Groq strict prompt returns exact fallback. | `matched=['FAQ-023', 'FAQ-010', 'FAQ-025']`, `used_llm=True`, `fallback=True`; returned `"I could not find this information in the provided dataset."` | `FAQ-023` (`0.4243`) | **Pass** |
| **TC-09** | Out-of-dataset | *"Who won the 2022 FIFA World Cup in Qatar?"* | Below `0.35` threshold; return exact fallback without calling Groq. | `matched=[]`, `used_llm=False`, `fallback=True`; returned `"I could not find this information in the provided dataset."` | `NONE` (`0.1084`) | **Pass** |
| **TC-10** | Empty / Invalid | `"   "` (also tested `""`, `"???"`, `"!@#"`) | Reject empty/invalid input and return exact fallback without calling Groq. | `matched=[]`, `used_llm=False`, `fallback=True`; returned `"I could not find this information in the provided dataset."` | `NONE` (`0.0000`) | **Pass** |

---

## 3. Additional Automated Verification Results

| Check | Description | Actual Result | Pass / Fail |
| :--- | :--- | :--- | :--- |
| **Python Compilation** | `python -m py_compile app.py src/*.py tests/test_chatbot.py` | Exited with code `0` (no syntax errors). | **Pass** |
| **JSON Loading & Provenance** | `test_load_json_dataset_and_preserve_provenance` | Loaded wrapper JSON (`records`), preserved `J-1` ID, row number `1`, and `LabDoc` source. | **Pass** |
| **Missing Values & Deduplication** | `test_missing_values_and_duplicate_removal` | Removed 1 duplicate & 1 empty row out of 4; retained partial row `R3` with `original_row_number=3`. | **Pass** |
| **Empty & Invalid Column Validation** | `test_empty_dataset_and_required_column_validation` | Raised `DatasetError` for empty CSV, header-only CSV, and missing required columns. | **Pass** |
| **Unit-Norm & Single-Pass Embedding** | `test_embeddings_are_normalized_and_not_recomputed_per_query` | Verified vector L2 norms `≈ 1.0` (`atol=1e-4`) and confirmed `embed_documents` is not called during `ask()`. | **Pass** |
| **Groq Error Handling** | `test_llm_fallback_and_error_handling` | Verified `AuthenticationError` handling without leaking API key. | **Pass** |
| **Streamlit Startup** | `streamlit run app.py --server.headless true` | `/_stcore/health` returned `ok` and `/` returned `HTTP 200`. | **Pass** |
