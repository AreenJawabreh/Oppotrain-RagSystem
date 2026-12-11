# CV Search AI Chatbot (RAG)

Ask questions about a pool of CVs in plain English and get answers grounded in the CVs themselves, with the source CV cited.

> "Who has Python experience?" · "Which candidates worked with React and Node.js?" · "Summarize the backend experience of the strongest candidate."

Built as a **Retrieval-Augmented Generation (RAG)** system: instead of letting the language model guess, it first searches the CVs for the most relevant passages and then answers **only** from them. If the information isn't in the CVs, it says so.

## Why it's useful

Recruiters and HR teams spend hours scanning CVs for the same few skills. This tool turns a folder of CVs into something you can *talk to*, and the same pattern works for any document collection: policies, product manuals, contracts, support tickets.

## How it works

```
Question ──► Embed question ──► Search Pinecone ──► Top 5 CV chunks ──► LLM answers from those chunks ──► Answer + sources
            (BGE, local)        (vector DB)                            (via OpenRouter)
```

1. **Embedding:** the question is turned into a vector with `BAAI/bge-small-en-v1.5` (runs locally with sentence-transformers).
2. **Retrieval:** a custom LangChain retriever queries the Pinecone index and returns the 5 most similar CV chunks, each tagged with its CV file name and similarity score.
3. **Generation:** a LangChain chain sends the chunks plus the question to an LLM through OpenRouter (default: `mistralai/mistral-7b-instruct:free`). The system prompt restricts it to the CV context and asks it to cite the CV file name.
4. **Response:** the answer comes back through the API, optionally with the retrieved chunks so you can check where it came from.

## Features

- **Grounded answers:** the model may only use the retrieved CV text, and it cites the source file
- **Transparency:** `show_context: true` returns the exact chunks the answer was based on
- **Streaming:** `/ask-stream` sends the answer word by word for a chat-like feel
- **FastAPI backend:** typed request/response models, health check, model loaded once at startup
- **Streamlit frontend:** a simple web page to ask questions
- **Docker:** container for the API
- **Configurable:** model, index and number of results are set through environment variables

## Tech stack

Python · FastAPI · LangChain · Pinecone · sentence-transformers (BGE) · OpenRouter LLM · Streamlit · Docker

## Project structure

```
.
├── app/
│   ├── main.py          # FastAPI app: /health, /ask, /ask-stream
│   └── rag.py           # Retriever, prompt and RAG chain
├── streamlit_app.py     # Web interface (calls the API)
├── requirements.txt
└── Dockerfile           # Runs the API
```

## Getting started

**Prerequisites:** Python 3.10+, a [Pinecone](https://www.pinecone.io/) index that already holds your CV chunks (each vector's metadata needs `text` and `doc_name`), and an [OpenRouter](https://openrouter.ai/) API key.

```bash
git clone https://github.com/AreenJawabreh/Oppotrain-RagSystem.git
cd Oppotrain-RagSystem

python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS / Linux

pip install -r requirements.txt
```

Create a `.env` file in the project root:

```env
PINECONE_API_KEY=your_pinecone_key
OPENROUTER_API_KEY=your_openrouter_key

# Optional (defaults shown)
PINECONE_INDEX=cv-rag
EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
OPENROUTER_MODEL=mistralai/mistral-7b-instruct:free
RETRIEVER_TOP_K=5
```

The embedding model must be the same one used to index the CVs.

### Run it

```bash
# Terminal 1: API on http://localhost:8000 (interactive docs at /docs)
uvicorn app.main:app --reload

# Terminal 2: web interface on http://localhost:8501
streamlit run streamlit_app.py
```

### Run the API with Docker

```bash
docker build -t cv-rag-api .
docker run -p 8000:8000 --env-file .env cv-rag-api
```

The container runs the API only. Start the Streamlit page separately with the command above.

## API

| Method | Endpoint | What it does |
|---|---|---|
| `GET` | `/health` | Returns `{"status": "ok"}` |
| `POST` | `/ask` | Full answer as JSON |
| `POST` | `/ask-stream` | Answer streamed as plain text |

**Example**

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Who has Python experience?", "show_context": true}'
```

```json
{
  "question": "Who has Python experience?",
  "answer": "…answer based on the CVs, citing the CV file names…",
  "context": "[Source: cv_01.pdf | Score: 0.82]\n…"
}
```

## Ideas for next steps

- Add an ingestion script that splits and uploads new CVs to Pinecone
- Filter by metadata (years of experience, location)
- Deploy the Streamlit page so it can be tried online

## About

Built by [Areen Jawabreh](https://areen-portfolio.vercel.app/) during the Gaza Sky Geeks (GSG) bootcamp.
I build AI chatbots, automations and web apps. [Get in touch](mailto:areenjawabreh55@gmail.com).
