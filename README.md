# RAG-Based Dataset Chatbot

A modular Retrieval-Augmented Generation (RAG) chatbot built with **Python**, **Pandas**, **Sentence Transformers (`all-MiniLM-L6-v2`)**, **FAISS CPU (`IndexFlatIP`)**, **Groq API**, and **Streamlit**, plus a **Vercel-ready web frontend + Node.js Serverless API** (`/api/*`).

- Full Python/Streamlit assignment documentation: [`rag-dataset-chatbot/README.md`](./rag-dataset-chatbot/README.md)
- Executed test report: [`rag-dataset-chatbot/test_report.md`](./rag-dataset-chatbot/test_report.md)
- Streamlit application: [`rag-dataset-chatbot/app.py`](./rag-dataset-chatbot/app.py)
- Sample demonstration dataset: [`rag-dataset-chatbot/data/college_faq.csv`](./rag-dataset-chatbot/data/college_faq.csv)

## Quick Start (Local Python / Streamlit on Windows)

```powershell
cd rag-dataset-chatbot
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
# Add your GROQ_API_KEY in .env
pytest tests\test_chatbot.py -v
streamlit run app.py
```

## Deploying Web Demo to Vercel

The repository root includes `vercel.json`, `vite.config.ts`, `src/App.tsx`, and serverless endpoints in `api/*.ts` (using pure TypeScript TF-IDF + n-gram cosine similarity and Groq REST calls so it stays well within Vercel's serverless size limits):

1. Push this repository to GitHub (make sure `.env` and `.venv/` are not pushed—`.gitignore` excludes them).
2. Import the repository at [vercel.com/new](https://vercel.com/new) with **Root Directory** set to `./` (default).
3. Under **Environment Variables**, add:
   - `GROQ_API_KEY` = your Groq API key
   - `GROQ_MODEL` = `openai/gpt-oss-20b`
4. Click **Deploy** (`Build Command`: `npm run build`, `Output Directory`: `dist`).
