# 🎬 Demo Video

## Wikipedia RAG Assistant — Live Demo

[![Demo Video](https://img.shields.io/badge/YouTube-Demo%20Video-red?style=for-the-badge&logo=youtube)](https://www.youtube.com/watch?v=lbMq_G_w7z0)

👉 **[Watch the 5-minute demo on YouTube](https://www.youtube.com/watch?v=lbMq_G_w7z0)**

---

## What's Covered in the Demo

| Timestamp | Topic |
|-----------|-------|
| 0:00 | System Overview — Architecture & file structure |
| ~1:00 | Live Demo — Data ingestion & question answering |
| ~3:00 | Technical Decisions — Model, embedding, vector DB choices |
| ~4:00 | Tradeoffs & Limitations |
| ~4:30 | Possible Improvements |

---

## Demo Queries Shown

### ✅ In-Domain (Correct Answers)
- "Who was Albert Einstein and what is he known for?"
- "Where is the Taj Mahal located?"
- "Compare the Eiffel Tower and the Colosseum"

### ❌ Out-of-Domain (I Don't Know)
- "Who is the President of Mars?"

---

## How to Run It Yourself

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Pull Ollama models
ollama pull llama3.2:3b
ollama pull nomic-embed-text

# 3. Ingest Wikipedia data
python ingestor.py

# 4. Start the UI
streamlit run app.py
```

Then open **http://localhost:8501** in your browser.
