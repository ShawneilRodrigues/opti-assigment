import sys
try:
    from agno.knowledge.embedder.sentence_transformer import SentenceTransformerEmbedder
    print("Successfully imported SentenceTransformerEmbedder")
    emb = SentenceTransformerEmbedder(id="all-MiniLM-L6-v2")
    print("Successfully initialized with id='all-MiniLM-L6-v2'")
    print(f"Dimensions: {emb.dimensions}")
    # Let's test embedding a simple phrase
    res = emb.get_embedding("Hello world")
    print(f"Embedding successful! Length: {len(res)}, first 5 elements: {res[:5]}")
except Exception as e:
    import traceback
    traceback.print_exc()
