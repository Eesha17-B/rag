import wikipedia, os

topics = [
    "Artificial intelligence", "Machine learning", "Deep learning",
    "Artificial neural network", "Natural language processing",
    "Computer vision", "Reinforcement learning",
]

os.makedirs("data", exist_ok=True)
for t in topics:
    page = wikipedia.page(t, auto_suggest=False)
    name = t.lower().replace(" ", "_") + ".txt"
    with open(os.path.join("data", name), "w", encoding="utf-8") as f:
        f.write(page.content)
    print("Saved", name)