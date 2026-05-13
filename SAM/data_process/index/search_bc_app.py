from fastapi import FastAPI, Query
from elasticsearch import AsyncElasticsearch
import asyncio
from openai import AsyncOpenAI

try:
    from pydantic import BaseModel
except ImportError:  # pragma: no cover - lightweight fallback for local editing
    class BaseModel:
        def __init_subclass__(cls, **kwargs):
            super().__init_subclass__(**kwargs)

        def __init__(self, **data):
            for key, value in data.items():
                setattr(self, key, value)
from typing import List, Optional
import json

app = FastAPI()
es = AsyncElasticsearch("http://localhost:9200")

class SearchRequest(BaseModel):
    queries: List[str]
    topk: Optional[int] = 10

async def get_embedding_from_vllm(texts, batch_size=10000):
    """Get embedding from vllm service running on localhost:25891"""
    client = AsyncOpenAI(
        api_key="not-needed",
        base_url="http://172.24.134.9:25891/v1/"
    )
    embeddings = []
    for i in range(0, len(texts), batch_size):
        response = await client.embeddings.create(
            input=texts[i:i+batch_size],
            model="bge-m3"
        )
        embeddings.extend([item.embedding for item in response.data])
    return embeddings

async def search_bcp_index(queries: List[str], top_k: int = 10):
    """Search documents using both semantic and text similarity with weighted scoring"""
    # Get query embeddings
    query_embeddings = await get_embedding_from_vllm(queries)
    
    msearch_body = ""
    for idx, query_embedding in enumerate(query_embeddings):
        # Prepare search body
        header = {}
        msearch_body += f"{json.dumps(header)}\n"
        search_body = {
            "size": top_k,
            "query": {
                "bool": {
                    "should": [
                        {
                            "script_score": {
                                "query": {"match_all": {}},
                                "script": {
                                    "source": "cosineSimilarity(params.query_vector, 'content_embedding') * 0.6",
                                    "params": {"query_vector": query_embedding}
                                }
                            }
                        },
                        {
                            "match": {
                                "text": {
                                    "query": queries[idx],
                                    "boost": 0.4
                                }
                            }
                        }
                    ]
                }
            },
            "_source": {
                "excludes": ["content_embedding"]
            }
        }
        msearch_body += f"{json.dumps(search_body)}\n"
    
    # Execute search
    results = await es.msearch(index="bcp", body=msearch_body)
    
    # Process results
    processed_results = []
    for i, result in enumerate(results['responses']):
        query_results = []
        if 'hits' in result:
            for hit in result['hits']['hits']:
                source = hit['_source']
                query_results.append({
                    'url': source.get('url', ''),
                    'docid': source.get('docid', ''),
                    'text': source.get('text', ''),
                    'score': hit['_score']
                })
        processed_results.append({
            'query': queries[i],
            'results': query_results
        })
    
    return processed_results

@app.post("/search")
async def search(request: SearchRequest):
    """Search service that handles batch queries"""
    try:
        results = await search_bcp_index(request.queries, request.topk)
        return {"results": results}
    except Exception as e:
        return {"error": str(e)}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
