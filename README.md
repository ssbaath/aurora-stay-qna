# AuroraStay Policy Assistant (RAG)

Internal proof of concept: hotel staff ask natural-language questions and get answers grounded
only in AuroraStay's policy documents, with the supporting source chunks.

## Structure
- `backend/`  Flask API (`app.py`, `rag_utils.py`), serialized FAISS index (`faiss_index/`), `requirements.txt`, `Dockerfile` (port 7860)
- `frontend/` Streamlit UI (`app.py`), `requirements.txt`, `Dockerfile` (port 8501)

## Run in GitHub Codespaces
1. Add the Codespaces secrets `OPENAI_API_KEY` and `OPENAI_API_BASE` for this repository.
2. Create a codespace on `main` (2-core is enough).
3. Backend:
   ```bash
   cd backend
   docker build -t aurora-backend .
   docker run --name backend --network host -e OPENAI_API_KEY="$OPENAI_API_KEY" -e OPENAI_API_BASE="$OPENAI_API_BASE" aurora-backend
   ```
   Set port 7860 to **Public** in the Ports tab.
4. Frontend (new terminal):
   ```bash
   cd frontend
   docker build -t aurora-frontend .
   docker run --name frontend --network host aurora-frontend
   ```
   Set port 8501 to **Public** and open its forwarded address.

## API
| Endpoint | Method | Body |
|---|---|---|
| `/` , `/health` | GET | - |
| `/v1/relevant_chunks` | POST | `query`, `k` |
| `/v1/answer` | POST | `query`, `k`, `model_name`, `temperature`, `top_p`, `max_tokens` |
| `/v1/answer_with_relevant_chunks` | POST | same as `/v1/answer` |
