# Document Q&A Assistant (RAG)

A chatbot that answers questions from a set of documents using
Retrieval-Augmented Generation. It uses only free, open-source tools
and runs locally.

## How it works
1. Documents are loaded and split into overlapping chunks
2. Each chunk is embedded with all-MiniLM-L6-v2 and stored in FAISS
3. A question retrieves the top-k similar chunks
4. Llama 3.2 (3B) via Ollama answers using only those chunks
5. The Streamlit app shows the answer with its source documents

## Setup
1. Install Python 3.10+ and [Ollama](https://ollama.com)
2. Pull the model: `ollama pull llama3.2:3b`
3. Create a virtual environment and install dependencies:
   ```
   python -m venv venv
   venv\Scripts\activate
   python -m pip install -r requirements.txt
   ```
4. Download the documents: `python download_data.py`
5. Build the index: `python build_index.py`
6. Run the app: `streamlit run app.py`

## Evaluation
```
python eval/evaluate.py
python eval/experiment.py
```
Results are saved in `eval/results.csv` and `eval/experiment_results.csv`.

## Project structure
- `src/`: loader, chunker, embedder, generator
- `eval/`: test set, evaluation and experiment scripts, results
- `app.py`: Streamlit chat interface
- `build_index.py`: builds the FAISS index
- `download_data.py`: downloads the Wikipedia articles
- `test_*.py`: small scripts used to test each pipeline stage
- `report.pdf`: project report

## Results

Final settings: chunk size 800, overlap 150, k = 4 (7 documents, 740 chunks).

| Metric | Result |
|---|---|
| Retrieval hit rate | 100% |
| Answer accuracy (manual, 14 questions) | 12 correct, 2 wrong |
| Answer accuracy (automatic keyword check) | 100% |
| Correct refusals (off-topic questions) | 2 / 2 |

Chunk-size experiment (retrieval hit rate):

| Chunk size | Overlap | k = 2 | k = 4 | k = 6 |
|---|---|---|---|---|
| 400 | 80 | 0.92 | 1.00 | 1.00 |
| 800 | 150 | 0.92 | 1.00 | 1.00 |
| 1200 | 200 | 1.00 | 1.00 | 1.00 |

![App screenshot](screenshot.png)

## Limitations

- The 3B model is less accurate than larger models, and answers can add details beyond the expected answer (for example, listing self-supervised learning as a fourth type of machine learning).
- FAISS always returns the k nearest chunks with no relevance cutoff, so even off-topic questions retrieve chunks. Only the prompt makes the model refuse them.
- The test set has only 14 questions, so the results are indicative, not statistically strong.
- The automatic keyword check is lenient, so manual grading was used as the stricter measure.

Full details are in the project report.