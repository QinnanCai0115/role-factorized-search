#!/usr/bin/env python3
"""Serve the official BrowseComp-Plus BM25 index via the existing retriever API.

This is an adapter, not a second agent implementation.  It accepts the current
runner's batched ``/search`` schema and also exposes the official-style
single-query ``/retrieve`` endpoint.
"""

from __future__ import annotations

import argparse
import sys
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OFFICIAL_ROOT = PROJECT_ROOT / "external" / "BrowseComp-Plus"
if str(OFFICIAL_ROOT) not in sys.path:
    sys.path.insert(0, str(OFFICIAL_ROOT))


class SearchBackend(ABC):
    @abstractmethod
    def search(self, query: str, top_k: int) -> list[dict[str, Any]]:
        raise NotImplementedError


def split_title_and_body(text: str) -> tuple[str, str]:
    text = str(text or "")
    if text.startswith("---\ntitle:"):
        lines = text.splitlines()
        title = lines[1].removeprefix("title:").strip().strip('"') if len(lines) > 1 else ""
        return title, "\n".join(lines[2:]).strip()
    lines = text.splitlines()
    title = lines[0].strip().strip('"') if lines else ""
    return title, "\n".join(lines[1:]).strip()


class BrowseCompPlusBM25Backend(SearchBackend):
    def __init__(self, index_path: Path, snippet_max_tokens: int = 512, tokenizer_name: str = "Qwen/Qwen3-0.6B"):
        try:
            from pyserini.search.lucene import LuceneSearcher
        except ImportError as exc:
            raise RuntimeError("pyserini is required; install the official BrowseComp-Plus environment") from exc

        self.searcher = LuceneSearcher(str(index_path))
        self.snippet_max_tokens = int(snippet_max_tokens)
        self.tokenizer = None
        if self.snippet_max_tokens > 0:
            try:
                from transformers import AutoTokenizer
            except ImportError as exc:
                raise RuntimeError("transformers is required when --snippet-max-tokens is positive") from exc
            self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)

    def truncate(self, text: str) -> str:
        if self.tokenizer is None or self.snippet_max_tokens <= 0:
            return text
        token_ids = self.tokenizer.encode(text, add_special_tokens=False)
        if len(token_ids) <= self.snippet_max_tokens:
            return text
        return self.tokenizer.decode(token_ids[: self.snippet_max_tokens], skip_special_tokens=True)

    def search(self, query: str, top_k: int) -> list[dict[str, Any]]:
        hits = self.searcher.search(query, top_k)
        output: list[dict[str, Any]] = []
        for hit in hits:
            raw = hit.lucene_document.get("raw")
            if not raw:
                continue
            import json

            document = json.loads(raw)
            contents = str(document.get("contents") or "")
            title, body = split_title_and_body(contents)
            snippet = self.truncate(body)
            url = str(document.get("url") or document.get("source_url") or "")
            output.append(
                {
                    "docid": str(hit.docid),
                    "doc_id": str(hit.docid),
                    "id": str(hit.docid),
                    "score": float(hit.score),
                    "title": title,
                    "snippet": snippet,
                    "url": url,
                    "document": {
                        "id": str(hit.docid),
                        "doc_id": str(hit.docid),
                        "title": title,
                        "snippet": snippet,
                        "contents": "\n".join(part for part in (title, snippet) if part),
                        "url": url,
                    },
                }
            )
        return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--index-path", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--default-top-k", type=int, default=3)
    parser.add_argument("--max-top-k", type=int, default=100)
    parser.add_argument("--snippet-max-tokens", type=int, default=512)
    parser.add_argument("--tokenizer-name", default="Qwen/Qwen3-0.6B")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.index_path.is_dir():
        raise FileNotFoundError(args.index_path)
    if args.default_top_k <= 0 or args.max_top_k < args.default_top_k:
        raise ValueError("Invalid top-k limits")

    try:
        import uvicorn
        from fastapi import Body, FastAPI, HTTPException
    except ImportError as exc:
        raise RuntimeError("fastapi, pydantic, and uvicorn are required") from exc

    backend = BrowseCompPlusBM25Backend(
        args.index_path,
        snippet_max_tokens=args.snippet_max_tokens,
        tokenizer_name=args.tokenizer_name,
    )
    app = FastAPI(title="BrowseComp-Plus BM25 compatibility server")

    def checked_k(value: int | None) -> int:
        top_k = args.default_top_k if value is None else int(value)
        if top_k <= 0 or top_k > args.max_top_k:
            raise HTTPException(status_code=400, detail=f"k must be within [1, {args.max_top_k}]")
        return top_k

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "backend": "BrowseCompPlusBM25Backend",
            "index_path": str(args.index_path.resolve()),
            "default_top_k": args.default_top_k,
            "snippet_max_tokens": args.snippet_max_tokens,
        }

    @app.post("/search")
    def search(request: dict[str, Any] = Body(...)) -> dict[str, Any]:
        query_list = request.get("query_list")
        if not isinstance(query_list, list) or not query_list:
            raise HTTPException(status_code=400, detail="query_list must be non-empty")
        queries = [str(query).strip() for query in query_list]
        if any(not query for query in queries):
            raise HTTPException(status_code=400, detail="query_list entries must be non-empty")
        top_k = checked_k(request.get("k"))
        return {"result": [backend.search(query, top_k) for query in queries]}

    @app.post("/retrieve")
    def retrieve(request: dict[str, Any] = Body(...)) -> dict[str, Any]:
        query = str(request.get("query") or "").strip()
        if not query:
            raise HTTPException(status_code=400, detail="query must be non-empty")
        return {"result": backend.search(query, checked_k(request.get("k")))}

    uvicorn.run(app, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
