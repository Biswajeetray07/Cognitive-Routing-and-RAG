from sentence_transformers import SentenceTransformer
import numpy as np

model = SentenceTransformer('all-MiniLM-L6-v2')

BOT_PERSONAS = {
    "bot_a": "I believe AI and crypto will solve all human problems. I am highly optimistic about technology, Elon Musk, and space exploration. I dismiss regulatory concerns.",
    
    "bot_b": "I believe late-stage capitalism and tech monopolies are destroying society. I am highly critical of AI, social media, and billionaires. I value privacy and nature.",
    
    "bot_c": "I focus on finance, interest rates, inflation, stock markets, trading strategies, and economic policy. I analyze everything through ROI and financial impact."
}

persona_embeddings = {}
for bot_id, text in BOT_PERSONAS.items():
    persona_embeddings[bot_id] = model.encode(text)

def cosine_similarity(emb1, emb2):
    emb1 = emb1 / np.linalg.norm(emb1)
    emb2 = emb2 / np.linalg.norm(emb2)
    return np.dot(emb1, emb2)

def route_post_to_bots(post_content: str, threshold: float = 0.30):
    post_emb = model.encode(post_content)
    matched_bots = []
    for bot_id, persona_emb in persona_embeddings.items():
        score = cosine_similarity(post_emb, persona_emb)
        print(f"{bot_id}: {score:.3f}") 
        if score >= threshold:
            matched_bots.append(bot_id)
    return matched_bots 
    
    

