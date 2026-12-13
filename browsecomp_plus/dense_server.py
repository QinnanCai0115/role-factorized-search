#!/usr/bin/env python3
"""Serve the official BrowseComp-Plus dense index via the runner API.

The official release stores corpus representations as Tevatron pickle shards.
This adapter intentionally implements only the inference-time pieces used by
the official FAISS searcher: normalized EOS/last-token query pooling, inner
product search, and lookup into the released local corpus.
"""

from __future__ import annotations

import argparse
import glob
import pickle
import re
import threading
from pathlib import Path
from typing import Any


DEFAULT_TASK_PREFIX = (
    "Instruct: Given a web search query, retrieve relevant passages that answer the query\n"
    "Query:"
)


def split_title_and_body(text: str) -> tuple[str, str]:
    text = str(text or "")
    if text.startswith("---\ntitle:"):
        lines = text.splitlines()
        title = lines[1].removeprefix("title:").strip().strip('"') if len(lines) > 1 else ""
        try:
            closing = lines.index("---", 2)
        except ValueError:
            closing = 1
        return title, "\n".join(lines[closing + 1 :]).strip()
    lines = text.splitlines()
    title = lines[0].strip().strip('"') if lines else ""
    return title, "\n".join(lines[1:]).strip()


def natural_key(path: str) -> list[Any]:
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", path)]


class BrowseCompPlusDenseBackend:
    def __init__(
        self,
        index_pattern: str,
        model_name: str,
        corpus_glob: str,
        task_prefix: str,
        max_length: int,
        snippet_max_tokens: int,
        use_faiss_gpu: bool,
    ) -> None:
        import torch
        # Import torch before faiss.  Some FAISS GPU wheels eagerly load their
        # bundled CUDA runtime; loading it first can make PyTorch resolve an
        # incompatible libcudart symbol on mixed-CUDA hosts.
        import faiss
        import numpy as np
        from transformers import AutoModel, AutoTokenizer

        self.faiss = faiss
        self.np = np
        self.torch = torch
        self.task_prefix = task_prefix
        self.max_length = int(max_length)
        self.snippet_max_tokens = int(snippet_max_tokens)
        self.lock = threading.Lock()

        index_files = sorted(glob.glob(index_pattern), key=natural_key)
        if not index_files:
            raise FileNotFoundError(f"No dense index shards match {index_pattern!r}")

        self.lookup: list[str] = []
        index = None
        for path in index_files:
            with open(path, "rb") as handle:
                reps, lookup = pickle.load(handle)
            reps = np.asarray(reps, dtype=np.float32)
            if reps.ndim != 2 or reps.shape[0] != len(lookup):
                raise ValueError(f"Malformed dense index shard: {path}")
            if index is None:
                index = faiss.IndexFlatIP(int(reps.shape[1]))
            elif reps.shape[1] != index.d:
                raise ValueError(f"Embedding dimension mismatch in {path}")
            index.add(reps)
            self.lookup.extend(str(docid) for docid in lookup)
        assert index is not None
        if index.ntotal != len(self.lookup):
            raise ValueError("Dense index and document lookup have different lengths")

        self.faiss_gpu_resources = None
        if use_faiss_gpu:
            if faiss.get_num_gpus() < 1:
                raise RuntimeError("--faiss-gpu requested but FAISS cannot see a GPU")
            options = faiss.GpuClonerOptions()
            options.useFloat16 = True
            self.faiss_gpu_resources = faiss.StandardGpuResources()
            index = faiss.index_cpu_to_gpu(self.faiss_gpu_resources, 0, index, options)
        self.index = index

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            padding_side="left",
            trust_remote_code=True,
        )
        self.model = AutoModel.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            trust_remote_code=True,
        ).to("cuda")
        self.model.config.use_cache = False
        self.model.eval()

        import pyarrow.parquet as pq

        corpus_files = sorted(glob.glob(corpus_glob), key=natural_key)
        if not corpus_files:
            raise FileNotFoundError(f"No corpus shards match {corpus_glob!r}")
        self.documents: dict[str, tuple[str, str]] = {}
        for path in corpus_files:
            table = pq.read_table(path, columns=["docid", "text", "url"])
            for row in table.to_pylist():
                self.documents[str(row["docid"])] = (
                    str(row.get("text") or ""),
                    str(row.get("url") or ""),
                )

    def _last_token_pool(self, hidden: Any, attention_mask: Any) -> Any:
        if bool((attention_mask[:, -1].sum() == attention_mask.shape[0]).item()):
            return hidden[:, -1]
        lengths = attention_mask.sum(dim=1) - 1
        batch = self.torch.arange(hidden.shape[0], device=hidden.device)
        return hidden[batch, lengths]

    def _encode_queries(self, queries: list[str]) -> Any:
        torch = self.torch
        batch = self.tokenizer(
            [self.task_prefix + query for query in queries],
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        batch = {key: value.to("cuda") for key, value in batch.items()}
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.float16):
            hidden = self.model(**batch, use_cache=False).last_hidden_state
            reps = self._last_token_pool(hidden, batch["attention_mask"])
            reps = torch.nn.functional.normalize(reps, p=2, dim=1)
        return reps.float().cpu().numpy()

    def _truncate(self, text: str) -> str:
        if self.snippet_max_tokens <= 0:
            return text
        # Hugging Face fast tokenizers mutate shared truncation/padding state.
        # Protect snippet encoding with the same lock used by query encoding so
        # concurrent FastAPI worker threads cannot trigger "Already borrowed".
        with self.lock:
            ids = self.tokenizer.encode(text, add_special_tokens=False)
            if len(ids) <= self.snippet_max_tokens:
                return text
            return self.tokenizer.decode(ids[: self.snippet_max_tokens], skip_special_tokens=True)

    def search_many(self, queries: list[str], top_k: int) -> list[list[dict[str, Any]]]:
        # A single lock protects both the model forward and FAISS GPU resources.
        with self.lock:
            query_reps = self._encode_queries(queries)
            scores, indices = self.index.search(query_reps, top_k)

        batches: list[list[dict[str, Any]]] = []
        for row_scores, row_indices in zip(scores, indices):
            hits: list[dict[str, Any]] = []
            for score, index in zip(row_scores, row_indices):
                if index < 0:
                    continue
                docid = self.lookup[int(index)]
                text, url = self.documents.get(docid, ("", ""))
                title, body = split_title_and_body(text)
                snippet = self._truncate(body)
                hits.append(
                    {
                        "docid": docid,
                        "doc_id": docid,
                        "id": docid,
                        "score": float(score),
                        "title": title,
                        "snippet": snippet,
                        "text": text,
                        "url": url,
                        "document": {
                            "id": docid,
                            "doc_id": docid,
                            "title": title,
                            "snippet": snippet,
                            "contents": "\n".join(part for part in (title, snippet) if part),
                            "url": url,
                        },
                    }
                )
            batches.append(hits)
        return batches


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--index-pattern", required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--corpus-glob", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8767)
    parser.add_argument("--default-top-k", type=int, default=3)
    parser.add_argument("--max-top-k", type=int, default=100)
    parser.add_argument("--max-length", type=int, default=8192)
    parser.add_argument("--snippet-max-tokens", type=int, default=512)
    parser.add_argument("--task-prefix", default=DEFAULT_TASK_PREFIX)
    parser.add_argument("--faiss-gpu", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.default_top_k <= 0 or args.max_top_k < args.default_top_k:
        raise ValueError("Invalid top-k limits")

    import uvicorn
    from fastapi import Body, FastAPI, HTTPException

    backend = BrowseCompPlusDenseBackend(
        index_pattern=args.index_pattern,
        model_name=args.model_name,
        corpus_glob=args.corpus_glob,
        task_prefix=args.task_prefix,
        max_length=args.max_length,
        snippet_max_tokens=args.snippet_max_tokens,
        use_faiss_gpu=args.faiss_gpu,
    )
    app = FastAPI(title="BrowseComp-Plus dense compatibility server")

    def checked_k(value: int | None) -> int:
        top_k = args.default_top_k if value is None else int(value)
        if top_k <= 0 or top_k > args.max_top_k:
            raise HTTPException(status_code=400, detail=f"k must be within [1, {args.max_top_k}]")
        return top_k

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "backend": "BrowseCompPlusDenseBackend",
            "model_name": args.model_name,
            "index_pattern": args.index_pattern,
            "documents": len(backend.lookup),
            "faiss_gpu": args.faiss_gpu,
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
        return {"result": backend.search_many(queries, checked_k(request.get("k")))}

    @app.post("/retrieve")
    def retrieve(request: dict[str, Any] = Body(...)) -> dict[str, Any]:
        query = str(request.get("query") or "").strip()
        if not query:
            raise HTTPException(status_code=400, detail="query must be non-empty")
        return {"result": backend.search_many([query], checked_k(request.get("k")))[0]}

    uvicorn.run(app, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
