from src.embedder import load_index
from src.generator import answer

db = load_index()

questions = [
    "What is machine learning?",          # change to match your topic
    "Who won the 2022 FIFA World Cup?",   # NOT in your docs, should say not found
]

for q in questions:
    reply, sources, hits = answer(db, q)
    print("\nQ:", q)
    print("A:", reply)
    print("Sources:", sources)