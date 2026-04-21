# from sentence_transformers import SentenceTransformer

# def test_embeddings():
#     # Load Model
#     model = SentenceTransformer('all-MiniLM-L6-v2')

#     # Sample Text
#     text = "AI is transforming the world"

#     # Generate Embeddings
#     embedding = model.encode(text)

#     # Print Results    
#     print("Embedding Vector (first 5 values):", embedding[:5])
#     print("Embedding Dimension: ", embedding.shape)

# if __name__ == "__main__":
#         test_embeddings()


from content_engine.graph import build_graph
from routing.router import BOT_PERSONAS

if __name__ == "__main__":
    graph = build_graph()

    bot_id = "bot_c"

    state = {
        "bot_id": bot_id,
        "persona": BOT_PERSONAS[bot_id],
        "topic": "",
        "query": "",
        "search_results": "",
        "post_content": ""
    }

    result = graph.invoke(state)

    print("Generated Post:\n", result["post_content"])