import click
import numpy as np
import requests


def cosine_similarity(a: list[float], b: list[float]) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


@click.command()
@click.option("--url", required=True, help="Base URL of the embedding service.")
def test_embeddings(url: str) -> None:
    texts = [
        "machine learning model deployment",
        "deploying AI models to production",
        "how to bake a chocolate cake",
    ]
    response = requests.post(f"{url}/embed", json={"inputs": texts}, timeout=30)
    response.raise_for_status()
    vectors = response.json()

    assert len(vectors) == len(texts)
    assert all(len(vector) == 384 for vector in vectors)

    similar = cosine_similarity(vectors[0], vectors[1])
    dissimilar = cosine_similarity(vectors[0], vectors[2])
    print(f"Similar pair similarity:    {similar:.4f}")
    print(f"Dissimilar pair similarity: {dissimilar:.4f}")
    assert similar > dissimilar


if __name__ == "__main__":
    test_embeddings()
