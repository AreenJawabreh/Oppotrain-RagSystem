# CV RAG Chat Application

A powerful Retrieval-Augmented Generation (RAG) application for querying and analyzing CV data. This project combines a **FastAPI backend** with a **Streamlit frontend** to provide an intelligent Q&A interface over a pool of CVs stored in Pinecone vector database.

## 🎯 Features

- **RAG Pipeline**: Retrieves relevant CV chunks and generates contextual answers using OpenAI's language model
- **FastAPI Backend**: High-performance REST API with streaming response support
- **Streamlit Frontend**: User-friendly web interface for asking questions about CVs
- **Vector Search**: Pinecone integration for semantic similarity search
- **Context Display**: Optional display of retrieved CV chunks for transparency
- **Health Check**: Built-in endpoint to verify API status
- **Docker Support**: Easy deployment with included Dockerfile

## 📋 Prerequisites

- Python 3.10+
- OpenAI API key
- Pinecone API key and index
- Git (for version control)

## ⚙️ Installation

### 1️⃣ Clone repository

```bash
git clone https://github.com/AreenJawabreh/Oppotrain-RagSystem.git
cd fastapiTask

### 2. Create a Virtual Environment (Recommended)

```bash
python -m venv venv
venv\Scripts\activate  # Windows
# or
source venv/bin/activate  # macOS/Linux
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

## 🔧 Configuration

Create a `.env` file in the project root with your credentials:

```env
OPENAI_API_KEY=your_openai_api_key_here
PINECONE_API_KEY=your_pinecone_api_key_here
PINECONE_ENVIRONMENT=your_pinecone_environment
PINECONE_INDEX_NAME=your_index_name
```

## 🚀 Running the Application

### Option 1: Run FastAPI Backend + Streamlit Frontend (Separate Terminals)

**Terminal 1 - Start FastAPI Backend:**
```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

**Terminal 2 - Start Streamlit Frontend:**
```bash
streamlit run streamlit_app.py
```

The Streamlit app will be available at `http://localhost:8501`

### Option 2: Run with Docker

```bash
docker build -t cv-rag-app .
docker run -p 8000:8000 -p 8501:8501 --env-file .env cv-rag-app
```

## 📁 Project Structure

```
.
├── Dockerfile              # Docker configuration for containerization
├── README.md              # This file
├── requirements.txt       # Python dependencies
├── streamlit_app.py       # Streamlit frontend application
└── app/
    ├── __init__.py        # Package initialization
    ├── main.py            # FastAPI application and endpoints
    └── rag.py             # RAG pipeline implementation
```

## 🔌 API Endpoints

### GET `/health`
Quick status check to confirm the API is running.

**Response:**
```json
{
  "status": "ok"
}
```

### POST `/ask`
Submit a question and receive an answer with optional context.

**Request Body:**
```json
{
  "question": "Who has Python experience?",
  "show_context": false
}
```

**Response:**
```json
{
  "question": "Who has Python experience?",
  "answer": "The answer based on CV analysis...",
  "context": null
}
```

If `show_context` is `true`, the `context` field will contain the retrieved CV chunks.

## 💡 How It Works

1. **User Input**: User asks a question through the Streamlit interface
2. **Embedding**: The question is converted to a vector embedding
3. **Retrieval**: Pinecone searches for similar CV chunks
4. **LLM Processing**: OpenAI's model generates an answer based on retrieved context
5. **Response**: Answer is returned to the user with optional context display

## 🛠️ Technologies Used

- **FastAPI**: Modern Python web framework for building APIs
- **Streamlit**: Rapid web app development framework
- **Pinecone**: Vector database for semantic search
- **LangChain**: Framework for building LLM applications
- **sentence-transformers**: For generating embeddings
- **OpenAI API**: Language model for answer generation
- **Uvicorn**: ASGI server for running FastAPI

## 📝 Notes

- The RAG pipeline is initialized once on FastAPI startup for efficiency
- Responses can include streaming support for large answers
- All dependencies are specified in `requirements.txt` for easy installation
- Docker support is included for containerized deployments

## 📄 License

This project is part of the GSG Bootcamp curriculum.

---

**Happy querying! 🚀**
