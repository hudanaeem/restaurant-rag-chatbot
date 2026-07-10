# 🍽️ RAG-Based Restaurant Chatbot

A Retrieval-Augmented Generation (RAG) chatbot for a restaurant application built using LangChain, FAISS, Hugging Face Embeddings, Ollama, and Streamlit.

The chatbot retrieves relevant information from a restaurant knowledge base and generates accurate, context-aware responses using the Llama 3.2 language model.

---

## Features

- Retrieval-Augmented Generation (RAG)
- Semantic Search
- FAISS Vector Database
- Hugging Face Embeddings
- Llama 3.2 via Ollama
- Streamlit Web Interface
- Multi-document Knowledge Base
- Conversation History
- Context-aware Responses

---

## Tech Stack

- Python
- Streamlit
- LangChain
- Ollama
- Llama 3.2
- FAISS
- Sentence Transformers
- Hugging Face

---

## Project Structure

```text
restaurant-rag-chatbot/
│
├── data/
├── vector_db/
├── screenshots/
├── app.py
├── create_vector_db.py
├── requirements.txt
└── README.md
```

---

## Installation

### Clone Repository

```bash
git clone https://github.com/yourusername/restaurant-rag-chatbot.git
```

### Navigate

```bash
cd restaurant-rag-chatbot
```

### Create Virtual Environment

```bash
python -m venv venv
```

### Activate

Windows

```bash
venv\Scripts\activate
```

Linux/macOS

```bash
source venv/bin/activate
```

### Install Packages

```bash
pip install -r requirements.txt
```

---

## Install Ollama

Install Ollama:

https://ollama.com

Download Llama 3.2:

```bash
ollama pull llama3.2
```

Run:

```bash
ollama serve
```

---

## Build the Vector Database

```bash
python create_vector_db.py
```

---

## Run the Application

```bash
streamlit run app.py
```

---

## Screenshots

(Add your screenshots here)

---

## Future Improvements

- PDF Knowledge Base
- Multiple Restaurants
- Voice Support
- User Authentication
- Online Deployment

---

## Author

Huda Naeem