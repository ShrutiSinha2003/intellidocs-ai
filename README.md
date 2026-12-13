# IntelliDocs AI: ask your PDF, see the source

Upload a PDF, ask a question, and get an answer that points to the exact passage it came from, highlighted on the real page.

IntelliDocs is a Retrieval-Augmented Generation (RAG) app. It finds the passages in your PDF that match your question and gives only those to the LLM, so answers stay tied to what the document actually says. Every claim in an answer carries a numbered citation you can click to check it.

**Try it live:** [Open IntelliDocs AI](https://intellidocs-ai-jqunknza8may37mjhbfdmw.streamlit.app)

## Why I built it

Reading long PDFs (notes, papers, reports) to find one answer is slow, and plain chatbots often make up answers that aren't in the document. Even when an answer is right, you can't easily check it. I wanted a tool that answers only from the file you give it and shows you where each answer came from.

## Features

- **Split reader:** the PDF on the left, the conversation on the right, filling the screen.
- **Real pages:** the document is shown as the actual PDF pages, with tables, figures and layout intact.
- **Clickable citations:** answers cite their sources as [1], [2], [3]. Click a number or a source card and the document scrolls to that passage, boxed in yellow on the page.
- **Grounded answers:** the model only sees the retrieved passages and is told to say so when the answer isn't in them.
- **Handles long documents:** opens with the first pages plus every page an answer cites, and loads more on demand.
- **Private by design:** the file is processed in memory and isn't stored; only the few matching passages are sent to the model.

## How it works

```
PDF ──► Extract text + positions ──► Split into chunks ──► TF-IDF vectors (in memory)
                                                                        │
Question ──► Vectorise ──► Top 3 chunks by cosine similarity ◄──────────┘
                                           │
                                           ▼
                         Groq LLM (question + numbered chunks)
                                           │
                                           ▼
          Answer with [1] [2] citations ──► highlight boxes on the real page
```

1. **Extract:** reads each page's text with pypdfium2, keeping where every character sits on the page.
2. **Chunk:** splits the text into overlapping passages of about 600 characters, cut on whole words.
3. **Vectorise:** turns each chunk into a TF-IDF vector, kept in memory for this session.
4. **Retrieve:** finds the three chunks most similar to the question.
5. **Generate:** sends the question and the numbered chunks to a Groq-hosted LLM, which answers only from them and cites them by number.
6. **Show the source:** renders the real page and draws highlight boxes over the cited passage, using the character positions from step 1.

## Tech stack

| Layer | Tools |
|---|---|
| Interface | Streamlit, custom HTML/CSS, a little JavaScript for citation links |
| PDF reading and rendering | pypdfium2 |
| Retrieval | Scikit-learn (TF-IDF, cosine similarity) |
| Generation | Groq API (picks the best available model automatically) |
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

Open `http://localhost:8501`, upload a PDF and start asking.

## Project structure

```
intellidocs-ai/
├── .streamlit/
│   └── config.toml    # Theme
├── app.py             # Streamlit app: PDF reading, retrieval, generation, UI
├── requirements.txt
└── README.md
```

## Limitations and next steps

- **Scanned PDFs** (images of text) can be viewed but not searched yet. Next step: add OCR.
- **TF-IDF matches keywords, not meaning.** Next step: switch to semantic embeddings (e.g. sentence-transformers) and compare retrieval quality.
- **Highlight size:** a citation highlights its whole retrieved passage (about 600 characters). Next step: narrow it to the sentences the answer actually used.
- **Multiple PDFs:** ask questions across several documents at once.

## Author

**Shruti Sinha**: [LinkedIn](https://www.linkedin.com/in/shruti-sinha-475a0628a) · [GitHub](https://github.com/ShrutiSinha2003)
