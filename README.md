# RAG Pipeline for Scientific Paper Q&A
End-to-end Retrieval-Augmented Generation system that answers questions over a corpus of ArXiv scientific papers. Built as a portfolio project demonstrating NLP engineering skills.
## Architecture
```
ArXiv API → PDF parsing → text chunking → HuggingFace embeddings → FAISS index
                                                                         ↓
User query → embed query → retrieve top-k chunks → prompt builder → Ollama (LLaMA 3) → answer
```
## Stack
| Component | Tool |
|-----------|------|
| Paper source | ArXiv API |
| PDF parsing | PyMuPDF |
| Text splitting | LangChain RecursiveCharacterTextSplitter |
| Embeddings | `all-MiniLM-L6-v2` (HuggingFace, local) |
| Vector store | FAISS (exact cosine similarity) |
| LLM | LLaMA 3 via Ollama (local, free) |
| UI | Streamlit |
## Setup
```bash
# Install dependencies
pip install arxiv pymupdf langchain langchain-text-splitters \
            faiss-cpu sentence-transformers ollama streamlit tqdm numpy

# Install Ollama from https://ollama.com, then pull the model
ollama pull llama3

# Start the Ollama server (keep running in a separate terminal)
ollama serve
```
## Run
```bash
# Fetch papers and parse into chunks
python fetch_and_parse.py
# Embed chunks and build FAISS index
python embed_and_index.py
# Test the full RAG pipeline
python rag_pipeline.py
# Evaluate retrieval faithfulness
python evaluation.py
# Launch the Streamlit UI
streamlit run app.py
```
## Evaluation
The pipeline is evaluated on 10 domain-specific questions using a semantic faithfulness metric: cosine similarity between the generated answer and the retrieved source chunks. A score above 0.4 indicates the answer is well-grounded in the retrieved context.
| Metric | Description |
|--------|-------------|
| Faithfulness | Semantic similarity between answer and sources |
| Retrieval score | Cosine similarity between query and top retrieved chunk |
## Project structure
```
rag_project/
├── data/
│   ├── papers/              # downloaded ArXiv PDFs
│   ├── chunks.json        # parsed text chunks
│   ├── faiss.index        # FAISS vector index
│   ├── chunk_meta.pkl     # chunk metadata
│   └── eval_results.json  # evaluation output
├── fetch_and_parse.py
├── embed_and_index.py
├── rag_pipeline.py
├── evaluation.py
├── app.py
└── README.md
```
