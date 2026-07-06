# E2M Assessment

A local, AI-powered document retrieval and Q&A system (RAG) designed to process files and answer questions based on their content using entirely local models.

## Tech Stack
- **Frontend**: [Streamlit](https://streamlit.io/) for a lightweight, interactive user interface.
- **Backend API**: [FastAPI](https://fastapi.tiangolo.com/) served by Uvicorn, handling file uploads and query processing.
- **AI Framework**: [LangChain](https://www.langchain.com/) for orchestrating the RAG (Retrieval-Augmented Generation) pipeline.
- **Vector Database**: [ChromaDB](https://www.trychroma.com/) for persisting and searching document embeddings.
- **Local Models (via Ollama)**: 
  - *Note: We utilize local models via Ollama to avoid API credit limitations and ensure completely free, private, and unlimited usage.*
  - **Embeddings**: `nomic-embed-text` (for converting text into searchable vector representations).
  - **LLM**: `llama3.2:latest` (for generating answers based on the retrieved context).

---

## How Chunking Works
When a document (e.g., PDF, TXT, MD) is uploaded, it must be broken into smaller pieces before it can be effectively embedded and searched. If we were to embed an entire document as a single vector, the specific details would become diluted, making accurate retrieval impossible.

1. **Extraction**: The file is parsed using LangChain's document loaders (`PyPDFLoader` or `TextLoader`), which extract the raw text content.
2. **Semantic Text Splitting**: The raw text is passed through a `RecursiveCharacterTextSplitter`. Rather than blindly cutting text at arbitrary character limits, this splitter attempts to keep semantically related pieces of text together. It splits on natural boundaries in a prioritized order: paragraphs (`\n\n`), then lines (`\n`), then words (` `), and finally individual characters if necessary.
   - **Chunk Size (`1000` characters)**: This is the target maximum size for each chunk. 1000 characters (roughly 150-250 words) represents an optimal balance—large enough to contain meaningful context (about 1-2 paragraphs), but small enough to ensure the resulting embedding vector remains highly specific to a single topic.
   - **Chunk Overlap (`200` characters)**: As the splitter creates consecutive chunks, it intentionally overlaps them by 200 characters. This "sliding window" approach acts as a safety net. It ensures that if a crucial sentence, concept, or paragraph is naturally split across a boundary, the overlapping context prevents information loss, allowing the LLM to still understand the full thought during retrieval.
   - **Metadata Tracking**: During the splitting process, metadata (such as the `source_file` name) is attached to every individual chunk. This allows the RAG system to trace exactly which file an answer came from and provide accurate citations.

---

## How Retrieval Works
When a user asks a question, the system finds the most relevant information from the uploaded documents to formulate an answer:
1. **Query Embedding**: The user's question is converted into a vector using the `nomic-embed-text` model.
2. **Similarity Search**: ChromaDB searches the vector store and retrieves the **top 4** most semantically similar document chunks (`k=4`).
3. **Prompt Formulation**: The retrieved text chunks are combined into a context block and inserted into a system prompt alongside the user's original question.
4. **Answer Generation**: The prompt is sent to the local `llama3.2:latest` model, which synthesizes a helpful answer strictly based on the provided context.
5. **Citations**: The frontend displays the generated answer along with the exact source file and text chunks used to generate it.

---

## Setup & Run

### Prerequisites

- Python 3.10+
- Ollama installed: https://ollama.com

### Pull Required Models

```bash
ollama pull nomic-embed-text
ollama pull llama3.2:latest
```

### Install Dependencies

```bash
git clone https://github.com/iam-anilsolanki/e2m_assessment.git
cd e2m_assessment

python -m venv venv

# Windows
venv\Scripts\activate

# Linux/macOS
source venv/bin/activate

pip install -r requirements.txt
```

### Start Ollama

```bash
ollama serve
```

### Run Backend

```bash
cd backend
uvicorn app:app --reload
```

Backend URL:

```text
http://localhost:8000
```

### Run Frontend

Open a new terminal and activate the virtual environment.

```bash
cd frontend
streamlit run streamlit_app.py
```

Frontend URL:

```text
http://localhost:8501
```

### Notes

- This project uses local Ollama models (`llama3.2:latest` and `nomic-embed-text`).
- No external API keys or paid AI services are required.
- Uploaded documents are stored and indexed locally using ChromaDB.
