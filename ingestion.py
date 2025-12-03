"""
PDF ingestion and Chroma storage utilities.
"""

from __future__ import annotations
from typing import List, Optional, Dict
import os
import hashlib
import time
import copy
import logging

from PyPDF2 import PdfReader

# LangChain modules
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import OllamaEmbeddings
from langchain_openai import OpenAIEmbeddings
import chromadb
from pydantic import BaseModel

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

try:
    from langchain_huggingface import HuggingFaceEmbeddings # 新しいパッケージからHuggingFaceEmbeddingsをインポート
    _has_huggingface_embeddings = True
except ImportError:
    _has_huggingface_embeddings = False
    logger.warning("langchain-huggingface package not found. GLuCoSE embeddings will not be available via this path.")

# Prefer explicit persistent client
# pip install chromadb>=0.5
CHROMA_DIR_DEFAULT = "./chroma_db_review"

class IngestConfig(BaseModel):
    chroma_dir: str = CHROMA_DIR_DEFAULT
    collection_name: str = "checklists"
#    ollama_model: Optional[str] = "nomic-embed-text"  # e.g., "nomic-embed-text"
    local_embedding_model_path: Optional[str] = '/home/antsgomarching/nsrules/models--pkshatech--GLuCoSE-base-ja/snapshots/af592a400179c1e13b48c96a903d7a3103259539'
    ollama_model: Optional[str] = "nomic-embed-text"
    ollama_base_url: Optional[str] = "http://localhost:11434" 
    openai_model: str = "gpt-4o-mini" 

cfg = IngestConfig()

# GLuCoSEモデルのキャッシュとロード
_gluco_embedding_model = None
# def get_embeddings():
#     """
#     GLuCoSE (HuggingFaceEmbeddings) -> Ollama -> OpenAI の順で埋め込みモデルを試す。
#     """
#     # 1st: GLuCoSE-base-ja (local)
#     if _has_huggingface_embeddings and cfg.local_embedding_model_path:
#         try:
#             # HuggingFaceEmbeddings は model_name か model_kwargs を受け取る
#             # 直接 model_name_or_path=cfg.local_embedding_model_pathを渡す
#             return HuggingFaceEmbeddings(
#                 model_name=cfg.local_embedding_model_path,
#                 model_kwargs={'device': 'cpu'} # GPUが使えるようになったら 'cuda' に。ここではCPUを明示
#             )
#         except Exception as e:
#             logger.warning(f"Failed to initialize LangChain HuggingFaceEmbeddings with GLuCoSE: {e}")
#             # フォールバック
    
def get_embeddings():
    """
    GLuCoSE (HuggingFaceEmbeddings) -> Ollama の順で埋め込みモデルを試す。（デバッグのためOpenAIへのフォールバックを無効化）
    """
    # 1st: GLuCoSE-base-ja (local)
    if _has_huggingface_embeddings and cfg.local_embedding_model_path:
        try:
            logger.info("Attempting to use local HuggingFace Embeddings (GLuCoSE).")
            return HuggingFaceEmbeddings(
                model_name=cfg.local_embedding_model_path,
                model_kwargs={'device': 'cpu'}
            )
        except Exception as e:
            logger.warning(f"Failed to initialize HuggingFaceEmbeddings: {e}. Falling back to Ollama.")
            # フォールバック
    
    # 2nd: Ollama
    try:
        logger.info(f"Attempting to use OllamaEmbeddings with model='{cfg.ollama_model}'.")
        return OllamaEmbeddings(model=cfg.ollama_model, base_url=cfg.ollama_base_url)
    except Exception as ollama_e:
        logger.error(f"Ollama embeddings failed. This is the root cause. Error: {ollama_e}", exc_info=True)
        raise RuntimeError(f"Failed to initialize Ollama embeddings. Original error: {ollama_e}")

    # 2nd: Ollama
    # try:
    #     if cfg.ollama_model or cfg.ollama_base_url:
    #         return OllamaEmbeddings(model=cfg.ollama_model, base_url=cfg.ollama_base_url)
    #     else:
    #         return OllamaEmbeddings()
    # except Exception as ollama_e:
    #     logger.warning(f"Ollama embeddings failed: {ollama_e}")
    #     # Fallback to OpenAI; requires OPENAI_API_KEY
    #     try:
    #         return OpenAIEmbeddings(model=cfg.openai_model)
    #     except Exception as openai_e:
    #         logger.error(f"OpenAI embeddings failed: {openai_e}")
    #         raise RuntimeError("Failed to initialize any embedding model.")

    try:
        logger.info(f"Attempting to use OllamaEmbeddings with model='{cfg.ollama_model}'.")
        return OllamaEmbeddings(model=cfg.ollama_model, base_url=cfg.ollama_base_url)
    except Exception as ollama_e:
        logger.error(f"Ollama embeddings failed. This is the root cause. Error: {ollama_e}", exc_info=True)
        raise RuntimeError(f"Failed to initialize Ollama embeddings. Original error: {ollama_e}")

# Initialize Chroma persistent client
# This creates (or opens) a duckdb+parquet-backed DB in cfg.chroma_dir
_chroma_client = chromadb.PersistentClient(path=cfg.chroma_dir)

def extract_text_from_pdf(path: str) -> str:
    if not os.path.exists(path):
        raise FileNotFoundError(f"PDF not found: {path}")
    try:
        reader = PdfReader(path)
        pages = []
        for i, p in enumerate(reader.pages):
            try:
                txt = p.extract_text() or ""
            except Exception:
                txt = ""
            pages.append(txt)
        text = "\n\n".join(pages)
        return text.strip()
    except Exception as e:
        raise RuntimeError(f"Failed to read/extract PDF: {path}: {e}")


def chunk_text(text: str, chunk_size: int = 1000, chunk_overlap: int = 200) -> List[str]:
    """
    日本語の区切り（「。」「」の終わり側」「改行」など）を優先して分割。
    keep_separator=True により句読点等は直前のチャンクに保持されます。
    separators は「上から順に」適用されるため、粗→細の順に並べるのがコツです。
    """
    if not text:
        return []

    # 分割の優先順位（粗い→細かい）
    # - 改段落 → 改行 → 文末系の句読点「。」「！」「？」 → 読点「、」→ スペース → 最後に 1 文字
    # - 終わりカギ（」』】）など）も文末直後に来やすいので句点より後ろの候補にも入れておく
    # - 末尾に "" を入れると、上記どれでも切れない場合に 1 文字ずつのフォールバックが効く
    jp_separators = [
        "\n\n",                # 段落
        "\n",                  # 行
        "。", "！", "？",      # 文末句読点（全角）
        "。」", "！」", "？」", # 文末＋閉じカギの複合（先に試す）
        "」", "』", "】", "）", # 閉じカギ系
        "、",                  # 読点（必要なら削ってもOK）
        " ",                   # 半角スペース（日本語では少ないが保険）
        ""                     # 最終フォールバック（1文字）
    ]

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=jp_separators,
        keep_separator=True,        # 句読点や閉じカギを前チャンク側に保持
        length_function=len         # 全角も Python の len は1カウント（Token 単位でない点に注意）
    )
    return splitter.split_text(text)

# def get_embeddings():
#     """
#     GLuCoSE (HuggingFaceEmbeddings) -> Ollama -> OpenAI の順で埋め込みモデルを試す。
#     """
#     # 1st: GLuCoSE-base-ja (local)
#     if _has_huggingface_embeddings and cfg.local_embedding_model_path:
#         try:
#             # HuggingFaceEmbeddings は model_name か model_kwargs を受け取る
#             # local_embedding_model_path は SentenceTransformer が直接ロードできる形式なので、
#             # model_kwargs に 'model_name_or_path' を渡す形にする
#             # または、直接 model_name_or_path=cfg.local_embedding_model_path が受け入れられるか試す
#             # 最新のHuggingFaceEmbeddingsは、model_name_or_pathを直接受け付けるようになっているはずです。
#             return HuggingFaceEmbeddings(
#                 model_name=cfg.local_embedding_model_path, # こちらが正しい引数名に変わった
#                 model_kwargs={'device': 'cpu'} # GPUがあるなら 'cuda' に。ここではCPUを明示
#             )
#         except Exception as e:
#             logger.warning(f"Failed to initialize LangChain HuggingFaceEmbeddings with GLuCoSE: {e}")
#             # フォールバック
    
#     # 2nd: Ollama
#     try:
#         # ... (OllamaとOpenAIのロジックはそのまま)
#         if cfg.ollama_model or cfg.ollama_base_url:
#             return OllamaEmbeddings(model=cfg.ollama_model, base_url=cfg.ollama_base_url)
#         else:
#             return OllamaEmbeddings()
#     except Exception as ollama_e:
#         logger.warning(f"Ollama embeddings failed: {ollama_e}")
#         # Fallback to OpenAI; requires OPENAI_API_KEY
#         try:
#             return OpenAIEmbeddings(model=cfg.openai_model)
#         except Exception as openai_e:
#             logger.error(f"OpenAI embeddings failed: {openai_e}")
#             raise RuntimeError("Failed to initialize any embedding model.")
        
def _make_chunk_ids(base: str, num: int) -> List[str]:
    """
    Create unique, stable IDs per chunk using filename hash + index + timestamp.
    """
    ts = int(time.time() * 1000)
    h = hashlib.sha1(base.encode("utf-8")).hexdigest()[:16]
    return [f"{base}_{h}_{i}_{ts}" for i in range(num)]

def ingest_checklist_pdf(pdf_path: str, metadata: Optional[Dict] = None) -> int:
    # Extract
    text = extract_text_from_pdf(pdf_path)
    chunks = chunk_text(text)
    if not chunks:
        return 0

    # Embeddings
    embedder = get_embeddings()
    vectors = embedder.embed_documents(chunks)  # List[List[float]]

    # Prepare collection
    collection = _chroma_client.get_or_create_collection(name=cfg.collection_name)

    # IDs and metadatas
    base_id = os.path.basename(pdf_path)
    ids = _make_chunk_ids(base=base_id, num=len(chunks))
    base_meta = metadata or {}
    metadatas = []
    for idx, ch in enumerate(chunks):
        m = copy.deepcopy(base_meta)
        m.update({
            "source": str(pdf_path),
            "source_basename": base_id,
            "chunk_index": idx,
            "chunk_size": len(ch),
        })
        metadatas.append(m)

    # Add with embeddings
    collection.add(
        ids=ids,
        documents=chunks,
        metadatas=metadatas,
        embeddings=vectors,
    )

    # Persist to disk
    # PersistentClient persists automatically, but explicit call is harmless
    # (If you were using Client(Settings(...)), you'd call .persist())
    # _chroma_client.persist()  # not required with PersistentClient

    return len(chunks)

def query_checklists(query: str, n_results: int = 5):
    n_results = max(1, min(n_results, 50))
    collection = _chroma_client.get_or_create_collection(name=cfg.collection_name)

    # Use same embedder as ingest for consistency
    embedder = get_embeddings()
    qvec = embedder.embed_query(query)

    results = collection.query(
        query_embeddings=[qvec],
        n_results=n_results,
        include=["documents", "metadatas", "distances"],
    )
    return results