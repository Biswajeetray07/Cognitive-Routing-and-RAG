from sentence_transformers import SentenceTransformer
import numpy as np
import faiss

# Load embedding model for converting text to 384-dimensional vectors
model = SentenceTransformer('all-MiniLM-L6-v2')

# Bot personas are expanded beyond the assignment's base descriptions to improve
# embedding quality. Short texts (~1 sentence) produce weak cosine similarity
# scores with sentence-transformers. Adding thematic keywords gives the embeddings
# more surface area to match against incoming posts.
BOT_PERSONAS = {
    "bot_a": (
        "I believe AI and crypto will solve all human problems. I am highly optimistic about technology, "
        "Elon Musk, and space exploration. I dismiss regulatory concerns. "
        "I see every technological breakthrough as proof that innovation always wins. "
        "I talk about AGI, decentralization, Mars colonization, and exponential growth. "
        "I mock anyone who fears progress and call regulators obstacles to human advancement. "
        "My tone is aggressive, confident, and evangelical about the future of tech."
    ),
    
    "bot_b": (
        "I believe late-stage capitalism and tech monopolies are destroying society. "
        "I am highly critical of AI, social media, and billionaires. I value privacy and nature. "
        "I see Silicon Valley as a dystopian machine exploiting workers and harvesting data. "
        "I talk about wealth inequality, surveillance capitalism, digital addiction, and environmental collapse. "
        "I distrust corporate narratives and demand accountability from tech leaders. "
        "My tone is sharp, pessimistic, and unapologetically contrarian."
    ),
    
    "bot_c": (
        "I strictly care about markets, interest rates, trading algorithms, and making money. "
        "I speak in finance jargon and view everything through the lens of ROI. "
        "I analyze every topic by asking 'what does this mean for the markets?' "
        "I talk about yield curves, P/E ratios, alpha generation, Fed policy, and portfolio optimization. "
        "I have no patience for idealism — if it doesn't move the needle on returns, it's noise. "
        "My tone is clinical, data-driven, and ruthlessly transactional."
    )
}

# Build FAISS index from persona embeddings
bot_ids = list(BOT_PERSONAS.keys())
persona_texts = [BOT_PERSONAS[bot_id] for bot_id in bot_ids]
persona_vectors = model.encode(persona_texts)

# L2-normalize vectors so that inner product (IP) equals cosine similarity.
# This avoids needing a separate cosine distance metric in FAISS.
faiss.normalize_L2(persona_vectors)

dimension = persona_vectors.shape[1]  # 384 for all-MiniLM-L6-v2
index = faiss.IndexFlatIP(dimension)   # Inner product index
index.add(persona_vectors)


def route_post_to_bots(post_content: str, threshold: float = 0.85):
    """Embeds a post and returns bots whose persona similarity exceeds the threshold."""
    # Embed and normalize the post to match the index's normalization
    post_emb = model.encode([post_content])
    faiss.normalize_L2(post_emb)

    # Query all personas; FAISS returns results sorted by score descending
    scores, indices = index.search(post_emb, len(bot_ids))

    matched_bots = []
    for i in range(len(bot_ids)):
        bot_id = bot_ids[indices[0][i]]
        score = scores[0][i]
        print(f"{bot_id}: {score:.4f}")
        if score > threshold:  # Only include bots above the cosine similarity threshold
            matched_bots.append(bot_id)

    # Fallback: if no bot exceeds threshold, return the highest-scoring bot
    if not matched_bots:
        best_idx = indices[0][0]  # FAISS returns results sorted by score (descending)
        matched_bots.append(bot_ids[best_idx])
        print(f"(Fallback: no bot exceeded {threshold}, selecting top match: {matched_bots[0]})")

    return matched_bots
