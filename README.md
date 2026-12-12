# IntelliDocs AI: chat with your PDFs

Upload a PDF, ask a question, and get an answer grounded in the document, not made up by the model.

IntelliDocs is a Retrieval-Augmented Generation (RAG) app. It finds the passages in your PDF that are relevant to your question and gives only those to the LLM, so answers stay tied to what the document actually says.

**Try it live:** [Open IntelliDocs AI](https://intellidocs-ai-jqunknza8may37mjhbfdmw.streamlit.app)


---

## Why I built it

Reading long PDFs (notes, papers, reports) to find one answer is slow, and plain chatbots often make up answers that aren't in the document. I wanted a tool that answers only from the file you give it.

## How it works

```
PDF ──► Extract text ──► Split into chunks ──► TF-IDF vectors (in memory)
                                                                     │
Question ──► Vectorise ──► Retrieve top matching chunks ◄────────────┘
                                   │
                                   ▼
                     Groq LLM (question + retrieved chunks)
                                   │
                                   ▼
                          Answer grounded in the PDF
```

1. **Extract:** pulls text out of the uploaded PDF.
2. **Chunk:** splits it into small overlapping passages so retrieval stays precise.
3. **Vectorise and store:** turns each chunk into a TF-IDF vector, kept in memory for this session.
4. **Retrieve:** finds the chunks most similar to the user's question.
5. **Generate:** sends the question and only those chunks to a Groq-hosted LLM, prompted to answer from the given context.

## Features

- Upload any text-based PDF
- Ask questions in plain language
- Answers grounded in retrieved passages, which reduces hallucinated output
- Fast responses through the Groq API
- A simple Streamlit interface with custom styling

## Tech stack

| Layer | Tools |
|---|---|
| Interface | Streamlit |
| Retrieval | Scikit-learn (TF-IDF, cosine similarity) |
| Generation | Groq API |
| Language | Python |

## Run it locally

```bash
git clone https://github.com/ShrutiSinha2003/intellidocs-ai.git
cd intellidocs-ai
pip install -r requirements.txt
```

Get a free API key from [console.groq.com](https://console.groq.com), then create a `.env` file:

```
GROQ_API_KEY=your_key_here
```


```bash
streamlit run app.py
```

Open http://localhost:8501, upload a PDF and start asking.

## Project structure

```
intellidocs-ai/
├── app.py             # Streamlit app and RAG pipeline
├── requirements.txt
└── README.md
```


## Limitations and next steps

- **Scanned PDFs** (images of text) aren't supported yet. Next step: add OCR.
- **TF-IDF matches keywords, not meaning.** Next step: switch to semantic embeddings (e.g. sentence-transformers) to compare retrieval quality.
- **Source citations:** show which page or passage each answer came from.
- **Multiple PDFs:** ask questions across several documents at once.

## Author

**Shruti Sinha**: [LinkedIn](https://www.linkedin.com/in/shruti-sinha-475a0628a) · [GitHub](https://github.com/ShrutiSinha2003)
