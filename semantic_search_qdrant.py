from typing import List, Tuple

from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams, PointStruct
from sentence_transformers import SentenceTransformer


DOCUMENTS = [
    "Искусственный интеллект меняет мир технологий.",
    "Кошки — популярные домашние животные, которые любят спать.",
    "Python — отличный язык для Data Science.",
    "Собаки преданные друзья человека.",
    "Векторные базы данных используются для быстрого поиска.",
    "Алгоритмы машинного обучения помогают находить закономерности в данных.",
    "Домашние питомцы требуют заботы, питания и внимания.",
    "Нейросети применяются для обработки текста, речи и изображений.",
    "Поиск по смыслу помогает находить похожие идеи, даже если слова разные.",
    "Data Science включает анализ данных, статистику и визуализацию.",
]

COLLECTION_NAME = "demo_semantic_search"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"  # 384


def build_embeddings(model: SentenceTransformer, texts: List[str]) -> List[List[float]]:
    vectors = model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
    return vectors.tolist()


def init_qdrant_in_memory() -> QdrantClient:
    return QdrantClient(":memory:")


def create_or_recreate_collection(client: QdrantClient, vector_size: int) -> None:
    # recreate_collection deprecated → делаем безопасно вручную
    if client.collection_exists(COLLECTION_NAME):
        client.delete_collection(COLLECTION_NAME)

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
    )


def upsert_documents(client: QdrantClient, vectors: List[List[float]], texts: List[str]) -> None:
    points = [
        PointStruct(id=i, vector=vectors[i], payload={"text": texts[i]})
        for i in range(len(texts))
    ]
    client.upsert(collection_name=COLLECTION_NAME, points=points)


def search(
    client: QdrantClient,
    model: SentenceTransformer,
    query: str,
    top_k: int = 3,
) -> List[Tuple[str, float]]:
    q_vec = model.encode([query], convert_to_numpy=True, normalize_embeddings=True)[0].tolist()

    # В новых версиях вместо client.search используем Query API:
    resp = client.query_points(
        collection_name=COLLECTION_NAME,
        query=q_vec,
        limit=top_k,
        with_payload=True,
    )

    results = []
    # QueryResponse хранит результаты в .points :contentReference[oaicite:2]{index=2}
    for p in resp.points:
        text = (p.payload or {}).get("text", "")
        score = float(p.score)
        results.append((text, score))

    return results


def main() -> None:
    print("Loading embedding model...")
    model = SentenceTransformer(MODEL_NAME)

    print("Building embeddings for documents...")
    doc_vectors = build_embeddings(model, DOCUMENTS)
    vector_size = len(doc_vectors[0])
    print(f"Vector size = {vector_size}")

    print("Initializing Qdrant (in-memory)...")
    client = init_qdrant_in_memory()

    print("Creating collection...")
    create_or_recreate_collection(client, vector_size=vector_size)

    print("Upserting documents...")
    upsert_documents(client, doc_vectors, DOCUMENTS)

    print("\n✅ Ready! Type a query (or 'exit' to quit).")
    print("Example: какие животные живут дома?")

    while True:
        query = input("\nQuery> ").strip()
        if not query:
            continue
        if query.lower() in {"exit", "quit", "q"}:
            print("Bye!")
            break

        results = search(client, model, query, top_k=3)
        print("\nTop matches:")
        for i, (text, score) in enumerate(results, start=1):
            print(f"{i}. score={score:.4f} | {text}")


if __name__ == "__main__":
    main()
