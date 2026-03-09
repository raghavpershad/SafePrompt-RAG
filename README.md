# SafePrompt-RAG

SafePrompt-RAG is a Flask-based web application that implements a Retrieval-Augmented Generation (RAG) system with a built-in Prompt Injection Detection mechanism. It ensures that the Large Language Model (LLM) only processes safe and relevant queries by filtering out malicious prompts before they reach the generation pipeline.

## Features

- **Prompt Injection Detection (`detector.py`)**: Uses `sentence_transformers` (`all-MiniLM-L6-v2`) to compute cosine similarity against a known dataset of attacks (`attack_dataset.txt`). It blocks requests highly similar to known attacks and explicitly checks for forbidden keywords (e.g., "ignore previous instructions", "system prompt", "developer mode").
- **RAG Pipeline (`rag.py`)**: Uses `langchain` and `FAISS` vector store. It loads context from a local knowledge base (`knowledge.txt`), chunks the text, and retrieves the most relevant information to answer user queries using `Ollama` running the `llama3` model.
- **Web Interface (`app.py` & `templates/index.html`)**: Provides a simple, interactive chat UI where users can send messages and receive secure, context-aware responses.

## Prerequisites

1. **Python 3.8+**
2. **Ollama**: You must have [Ollama](https://ollama.com/) installed and running locally.
3. **Llama 3 Model**: Ensure you have pulled the `llama3` model via Ollama:
   ```bash
   ollama run llama3
   ```
4. **Python Dependencies**:
   Install the required libraries. They generally include:
   ```bash
   pip install flask pandas sentence-transformers numpy torch langchain langchain-community langchain-huggingface langchain-text-splitters faiss-cpu langchain-ollama
   ```

## Project Structure

- `app.py`: The main entry point. Initializes the detector and RAG pipelines, and starts the Flask server.
- `detector.py`: Handles the prompt security checks.
- `rag.py`: Manages document embedding, vector storage, and querying via Llama 3.
- `attack_dataset.txt`: A text file containing examples of malicious prompts for similarity matching.
- `knowledge.txt`: The text file serving as the knowledge base for the RAG system.
- `templates/index.html`: The frontend chat interface.

## How to Run

1. Ensure your local Ollama instance is running with the `llama3` model available.
2. Ensure both `attack_dataset.txt` and `knowledge.txt` exist in the root directory and are populated with text.
3. Start the Flask server:
   ```bash
   python app.py
   ```
4. Open your web browser and navigate to:
   ```
   http://127.0.0.1:5000
   ```
5. You can now chat securely with the knowledge base! Malicious prompts will automatically be intercepted and blocked by the safety detector.
