"""
Precompute and persist catalog embeddings.

Run once, or whenever data/procedures_catalog.xlsx changes. Run from the project root:

    python src/build_embeddings.py

Reads API_KEY and BASE_URL from .env.
"""

import argparse
import os

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

EMB_MODEL = "text-embedding-3-large"
CATALOG_PATH = "data/procedures_catalog.xlsx"
OUTPUT_FILE = "data/catalog_embeddings.npy"


def build_embedding_text(row):
    return f"{row['Trámite']}\n{row['Descripción']}".strip()


def embed_texts(texts, client, model=EMB_MODEL, batch_size=100):
    vecs = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        resp = client.embeddings.create(model=model, input=batch)
        vecs.extend([d.embedding for d in resp.data])
    return np.array(vecs, dtype=np.float32)


def main():
    parser = argparse.ArgumentParser(description="Precompute embeddings for the procedure catalog")
    parser.add_argument("--api-key", default=os.environ.get("API_KEY"))
    parser.add_argument("--base-url", default=os.environ.get("BASE_URL"))
    parser.add_argument("--catalog", default=CATALOG_PATH)
    parser.add_argument("--output", default=OUTPUT_FILE)
    args = parser.parse_args()

    if not args.api_key or not args.base_url:
        parser.error("--api-key and --base-url required (or API_KEY / BASE_URL in .env)")

    catalog_df = pd.read_excel(args.catalog)
    catalog_df = catalog_df.dropna(subset=["Trámite"]).reset_index(drop=True)
    catalog_df["embed_text"] = catalog_df.apply(build_embedding_text, axis=1)

    print(f"Catalog loaded: {len(catalog_df)} procedures from {args.catalog}")

    client = OpenAI(api_key=args.api_key, base_url=args.base_url)

    print(f"Generating embeddings with {EMB_MODEL}...")
    embeddings = embed_texts(catalog_df["embed_text"].tolist(), client)

    np.save(args.output, embeddings)
    print(f"Embeddings saved to {args.output} (shape: {embeddings.shape})")


if __name__ == "__main__":
    main()
