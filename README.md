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
- `eval/`: test set and evaluation scripts
- `app.py`: Streamlit chat interface
- `build_index.py`: builds the FAISS index

## Results
(Add your hit rate, accuracy, and a screenshot of the app here.)

## Limitations
(Add 2-3 failure cases you found.)