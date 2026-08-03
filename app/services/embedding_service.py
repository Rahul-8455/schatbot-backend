"""Embedding generation via OpenAI or AWS Bedrock.

This module hides provider-specific details behind a uniform
``get_embeddings`` function that always returns a list of float vectors.
"""
from typing import List

from app.config import get_settings


def get_embeddings_openai(texts: List[str]) -> List[List[float]]:
    """Generate embeddings for multiple texts using the OpenAI API."""
    from openai import OpenAI

    settings = get_settings()
    client = OpenAI(api_key=settings.openai_api_key)
    # The OpenAI client supports batching via the ``input`` field.
    response = client.embeddings.create(
        model=settings.openai_embedding_model,
        input=texts,
    )
    return [item.embedding for item in response.data]


def get_embeddings_bedrock(texts: List[str]) -> List[List[float]]:
    """Generate embeddings using an AWS Bedrock embedding model (e.g. Titan)."""
    import boto3
    import json

    settings = get_settings()
    client = boto3.client("bedrock-runtime", region_name=settings.aws_region)
    model_id = settings.bedrock_embedding_model_id
    embeddings: List[List[float]] = []
    for text in texts:
        body = json.dumps({"inputText": text})
        resp = client.invoke_model(modelId=model_id, body=body, contentType="application/json")
        result = json.loads(resp["body"].read())
        # Titan-style models usually expose a single vector under ``embedding``;
        # some variants use ``embeddings``—we support both for robustness.
        vec = result.get("embedding", result.get("embeddings", [[]])[0])
        embeddings.append(vec)
    return embeddings


def get_embeddings(texts: List[str]) -> List[List[float]]:
    """Return embeddings for the given list of texts.

    The actual provider (OpenAI vs Bedrock) is selected at runtime based
    on the ``use_bedrock`` flag in configuration.
    """
    if not texts:
        return []
    settings = get_settings()
    if settings.use_bedrock:
        return get_embeddings_bedrock(texts)
    return get_embeddings_openai(texts)
