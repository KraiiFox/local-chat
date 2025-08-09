from sentence_transformers import SentenceTransformer, CrossEncoder
from semantic_router.encoders import HuggingFaceEncoder
from semantic_chunkers import StatisticalChunker
import faiss


class FaissIndex:
    def __init__(self, cross_encoder_name=r"cross-encoder/ms-marco-MiniLM-L-6-v2", 
                chunker_encoder_path=r"sentence-transformers/all-MiniLM-L6-v2", 
                backend="torch"):
        try:
            self.encoder = HuggingFaceEncoder(name=chunker_encoder_path)
            self.chunker = StatisticalChunker(encoder=self.encoder)
            self.model = SentenceTransformer(chunker_encoder_path)
            self.cross_model = CrossEncoder(cross_encoder_name)
            self.sentences = []
            self.sources = []
            self.index = None
        except Exception as e:
            raise RuntimeError(
                f"Failed to initialize FaissIndex: {e}\n"
                "Please ensure models are downloaded and accessible at:\n"
                f"- Chunker encoder: {chunker_encoder_path}\n"
                f"- Cross encoder: {cross_encoder_name}"
            ) from e
        
    def get_sentence_embeddings(self, text):
        if not self.encoder: return [], None # Check if initialized
        values = self.chunker(docs=[text])
        chunks = [c.content for chunk in values for c in chunk]
        embeddings = self.model.encode(chunks, normalize_embeddings=True)
        return chunks, embeddings

    def create_faiss_index(self, embeddings):
        if embeddings is None or embeddings.shape[0] == 0: return None
        dimension = embeddings.shape[1]
        index = faiss.IndexFlatIP(dimension)
        # Use IndexIDMap to easily remove vectors later if needed
        # index = faiss.IndexIDMap(faiss.IndexFlatIP(dimension))
        index.add(embeddings)
        return index

    def add_to_index(self, text, source):
        if not self.encoder: return # Check if initialized
        chunks, embeddings = self.get_sentence_embeddings(text)
        if not chunks: return # Skip if no chunks generated

        self.sentences.extend(chunks)
        source_list = [source] * len(chunks)
        self.sources.extend(source_list)

        if self.index is None:
            self.index = self.create_faiss_index(embeddings)
        elif embeddings is not None and embeddings.shape[0] > 0:
             try:
                 self.index.add(embeddings)
             except Exception as e:
                 print(f"Error adding to FAISS index {e}")

    def search(self, compare, top_related_content=5, similarity_threshold=0.1): # Lowered default threshold slightly
        if self.index is None or self.index.ntotal == 0 or not self.encoder:
             return []

        xquery = self.model.encode([compare], normalize_embeddings=True)
        # Ensure k is not greater than the number of items in the index
        k = min(top_related_content, self.index.ntotal)
        if k == 0: return []

        try:
            D, related_indices = self.index.search(xquery, k)
        except Exception as e:
             print(f"Error searching FAISS index: {e}")
             return []

        # Filter based on distance threshold if needed (IP distance is cosine similarity, higher is better)
        # D[0] contains similarities. Let's use a simple threshold.
        valid_indices = [idx for i, idx in enumerate(related_indices[0]) if D[0][i] > -1] # Basic check if idx is valid
        if not valid_indices: return []

        initial_results = []
        for idx in valid_indices:
             if 0 <= idx < len(self.sentences): # Boundary check
                 initial_results.append({
                    "text": self.sentences[idx],
                    "source": self.sources[idx]
                 })
             else:
                 print(f"Warning: Index {idx} out of bounds for sentences (len={len(self.sentences)})")


        if not initial_results: return []

        # Rerank using CrossEncoder
        sentence_pairs = [[compare, sentence["text"]] for sentence in initial_results]
        if not sentence_pairs: return []

        try:
            scores = self.cross_model.predict(sentence_pairs)
        except Exception as e:
            print(f"Error during cross-encoder reranking: {e}")
            return initial_results # Return initial results if reranking fails

        # Combine results with scores and sort
        reranked_results_with_scores = []
        for i, sentence_data in enumerate(initial_results):
             if i < len(scores):
                 reranked_results_with_scores.append({
                     "text": sentence_data["text"],
                     "source": sentence_data["source"],
                     "score": scores[i]
                 })

        # Sort by score descending
        reranked_results_with_scores.sort(key=lambda x: x["score"], reverse=True)

        # Filter by similarity threshold and limit
        final_results = [
             res for res in reranked_results_with_scores if res["score"] >= similarity_threshold
        ]

        # Debugging output
        # print(f"Initial search results: {initial_results}")
        # print(f"Reranked scores: {scores}")
        # print(f"Final filtered results (score >= {similarity_threshold}): {final_results[:top_related_content]}")

        return final_results[:top_related_content]

    def has_index(self):
        return self.index is not None and self.index.ntotal > 0

    def delete_index(self):
        if self.index:
            self.index.reset()
        # Keep models loaded, just clear data
        self.index = None
        self.sentences = []
        self.sources = []
