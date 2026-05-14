import asyncio
import argparse
import os

from elasticsearch import Elasticsearch
from my_own_tools import get_tokenizer, load_jsonl
from openai import AsyncOpenAI

tokenizer = get_tokenizer()

DEFAULT_ES_URL = os.environ.get("ES_URL", "http://localhost:9200")
DEFAULT_ES_INDEX = os.environ.get("ES_INDEX_NAME", "bcp")
DEFAULT_EMBED_BASE_URL = os.environ.get("EMBED_BASE_URL", "http://localhost:25679/v1/")
DEFAULT_EMBED_MODEL = os.environ.get("EMBED_MODEL", "bge-m3")
DEFAULT_EMBED_API_KEY = os.environ.get("EMBED_API_KEY", "not-needed")
DEFAULT_CORPUS_JSONL = os.environ.get("BCP_CORPUS_JSONL", "")
DEFAULT_VECTOR_DIMS = int(os.environ.get("EMBED_VECTOR_DIMS", "1024"))

es = Elasticsearch(DEFAULT_ES_URL)


async def get_embedding_from_vllm(text):
    """Get embedding from an OpenAI-compatible embedding service."""
    client = AsyncOpenAI(
        api_key=DEFAULT_EMBED_API_KEY,
        base_url=DEFAULT_EMBED_BASE_URL,
    )

    response = await client.embeddings.create(
        input=text,
        model=DEFAULT_EMBED_MODEL,
        )
    return response.data[0].embedding


def create_index(index_name=DEFAULT_ES_INDEX, vector_dims=DEFAULT_VECTOR_DIMS):
    """Create Elasticsearch index with mappings

    Args:
        index_name: Name of the ES index to create
    """
    # Create index with mappings
    mapping = {
        "mappings": {
            "properties": {
                "url": {"type": "keyword"},
                "docid": {"type": "keyword"},
                "text": {"type": "text"},
                "content_embedding": {"type": "dense_vector", "dims": vector_dims}
            }
        }
    }

    if es.indices.exists(index=index_name):
        es.indices.delete(index=index_name)
    es.indices.create(index=index_name, body=mapping)

def truncate_text(text, max_length=2048):
    """Truncate text to max_length"""
    return tokenizer.decode(tokenizer.encode(text)[:max_length])


async def index_documents(data, index_name=DEFAULT_ES_INDEX, batch_size=25, max_length=2048):
    """Index documents into Elasticsearch with embeddings

    Args:
        data: List of dicts with keys: url, docid, content
        index_name: Name of the ES index to index into
    """
    for i in range(0, len(data), batch_size):
        print(f"Processing batch {i//batch_size + 1} of {len(data)//batch_size}")
        batch = data[i:i+batch_size]

        # Get embeddings for current batch
        valid_data = []
        embedding_tasks = []
        for item in batch:
            try:
                embedding_tasks.append(get_embedding_from_vllm(truncate_text(item["text"], max_length=max_length)))
                valid_data.append(item)
            except Exception as e:
                print(f"Error processing item: {e}")
                continue

        embeddings = await asyncio.gather(*embedding_tasks)

        # Build bulk data for current batch
        bulk_data = []
        for doc, embedding in zip(valid_data, embeddings):
            doc["content_embedding"] = embedding
            bulk_data.append({"index": {"_index": index_name}})
            bulk_data.append(doc)

        # Bulk index current batch
        es.bulk(body=bulk_data)
        es.indices.refresh(index=index_name)


async def add_webpages_to_index(webpages, index_name=DEFAULT_ES_INDEX, batch_size=100, max_length=2048):
    """Add a list of webpages to the Elasticsearch index

    Args:
        webpages: List of dicts with keys: url, docid, content
        index_name: Name of the ES index to add to.
    """
    if not webpages:
        print("No webpages to add")
        return

    print(f"Adding {len(webpages)} webpages to index '{index_name}'")

    # Check existing URLs in the index

    # Filter out webpages with existing URLs
    new_webpages = webpages


    # Process in batches
    total_processed = 0

    for i in range(0, len(new_webpages), batch_size):
        batch = new_webpages[i:i+batch_size]
        print(f"Processing batch {i//batch_size + 1} of {(len(new_webpages)-1)//batch_size + 1}")

        # Get embeddings for current batch
        valid_data = []
        embedding_tasks = []

        for webpage in batch:
            try:
                # Validate required keys
                if not all(key in webpage for key in ["url", "docid", "text"]):
                    print(f"Skipping webpage missing required keys: {webpage.get('url', 'unknown')}")
                    continue

                embedding_tasks.append(get_embedding_from_vllm(truncate_text(webpage["text"], max_length=max_length)))
                valid_data.append(webpage)
            except Exception as e:
                print(f"Error processing webpage {webpage.get('url', 'unknown')}: {e}")
                continue

        if not valid_data:
            continue

        # Get embeddings
        try:
            embeddings = await asyncio.gather(*embedding_tasks)
        except Exception as e:
            print(f"Error getting embeddings for batch: {e}")
            continue

        # Build bulk data for current batch
        bulk_data = []
        for webpage, embedding in zip(valid_data, embeddings):
            webpage_doc = webpage.copy()
            webpage_doc["content_embedding"] = embedding
            bulk_data.append({"index": {"_index": index_name}})
            bulk_data.append(webpage_doc)

        # Bulk index current batch
        try:
            response = es.bulk(body=bulk_data)
            print(response)
            if response.get("errors"):
                print(f"Some documents failed to index in batch {i//batch_size + 1}")
            total_processed += len(valid_data)
            print(f"Successfully indexed {len(valid_data)} webpages (total: {total_processed})")
        except Exception as e:
            print(f"Error bulk indexing batch: {e}")
            continue

    # Refresh index
    try:
        es.indices.refresh(index=index_name)
        print(f"Index refresh completed. Total new webpages added: {total_processed}")
    except Exception as e:
        print(f"Error refreshing index: {e}")


def parse_args():
    parser = argparse.ArgumentParser(description="Build an Elasticsearch index for BrowseCompPlus corpus JSONL.")
    parser.add_argument("--corpus-jsonl", default=DEFAULT_CORPUS_JSONL, help="Corpus JSONL path. Defaults to BCP_CORPUS_JSONL.")
    parser.add_argument("--es-url", default=DEFAULT_ES_URL, help="Elasticsearch URL. Defaults to ES_URL or http://localhost:9200.")
    parser.add_argument("--index-name", default=DEFAULT_ES_INDEX, help="Elasticsearch index name. Defaults to ES_INDEX_NAME or bcp.")
    parser.add_argument("--embed-base-url", default=DEFAULT_EMBED_BASE_URL, help="OpenAI-compatible embedding base URL.")
    parser.add_argument("--embed-model", default=DEFAULT_EMBED_MODEL, help="Embedding model name.")
    parser.add_argument("--embed-api-key", default=DEFAULT_EMBED_API_KEY, help="Embedding API key.")
    parser.add_argument("--vector-dims", type=int, default=DEFAULT_VECTOR_DIMS, help="Dense vector dimension.")
    parser.add_argument("--batch-size", type=int, default=25, help="Indexing batch size.")
    parser.add_argument("--max-length", type=int, default=2048, help="Maximum tokens per indexed document.")
    return parser.parse_args()


def configure_runtime(args) -> None:
    global DEFAULT_EMBED_API_KEY, DEFAULT_EMBED_BASE_URL, DEFAULT_EMBED_MODEL, es

    DEFAULT_EMBED_API_KEY = args.embed_api_key
    DEFAULT_EMBED_BASE_URL = args.embed_base_url
    DEFAULT_EMBED_MODEL = args.embed_model
    es = Elasticsearch(args.es_url)


if __name__ == "__main__":
    args = parse_args()
    if not args.corpus_jsonl:
        raise ValueError("--corpus-jsonl or BCP_CORPUS_JSONL is required.")
    configure_runtime(args)
    data = load_jsonl(args.corpus_jsonl)
    create_index(index_name=args.index_name, vector_dims=args.vector_dims)
    asyncio.run(
        index_documents(
            data,
            index_name=args.index_name,
            batch_size=args.batch_size,
            max_length=args.max_length,
        )
    )
