# -*- coding: utf-8 -*-
from typing import Any, Dict, List, TypedDict, Optional
import logging
import re

from langgraph.graph import StateGraph, START, END
from langchain_core.messages import HumanMessage, SystemMessage

# 外部モジュール  
from ingestion import query_checklists 
from llm_wrapper import OllamaLLM, OllamaConfig

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

# -----------------------------
# State 型定義（入出力のキーを明示）
# -----------------------------
class ReviewState(TypedDict, total=False):
    # 入力
    program_text: str
    model_name: str          # 例: "qwen3"（Ollama に pull 済みのタグを指定）
    temperature: float

    # 途中生成物
    generated_query: str     # LLMが生成した検索クエリ
    checklist_hits: List[str]
    prompt: str
    review: str

    # 最終出力
    final_review_text: str

# -----------------------------
# ユーティリティ
# -----------------------------
MAX_PROGRAM_CHARS = 2000    # レビュー対象の最大文字数（UI/モデルに合わせて調整）
MAX_CHECKLIST_CHARS = 2000  # チェックリスト結合の最大文字数

def _normalize_hits(hits: Any) -> List[str]:
    """
    hits を List[str] に正規化する。
    - List[str] ならそのまま
    - List[List[str]] ならフラット化
    - それ以外は文字列化して単一要素扱い
    """
    if not hits:
        return []
    if isinstance(hits, list):
        flat: List[str] = []
        for item in hits:
            if isinstance(item, list):
                flat.extend([str(x) for x in item])
            else:
                flat.append(str(item))
        return flat
    return [str(hits)]

# -----------------------------
# ノード実装
# -----------------------------
def node_generate_query(state: ReviewState) -> Dict[str, Any]:
    program_text = str(state.get("program_text", "") or "")
    model_name = str(state.get("model_name", "gpt-oss") or "gpt-oss") # gpt-ossを使っているとのこと
    temperature = float(state.get("temperature", 0.0) or 0.0)

    # プロンプトは前回の修正案を維持（System/Userメッセージ分離型）
    query_gen_system_message_content = (
        "あなたはC言語コードレビューチェックリストの検索キーワードを生成する専門家です。"
        "以下の【C言語プログラム抜粋】を基に、最も関連性の高いC言語プログラミング概念に関連するキーワードを5つだけ生成してください。\n"
        "**出力はカンマ区切りのキーワードリストのみとし、それ以外の説明、コメント、コード、余計な情報は一切含めないでください。**"
    )

    query_gen_user_message_content = (
        "キーワードの例: メモリ管理,ポインタの安全性,エラーハンドリング,命名規則,動的配列\n"
        f"【C言語プログラム抜粋】\n{program_text[:2000]}\n"
        "生成するキーワード:"
    )

    cfg = OllamaConfig(model_name=model_name, base_url="http://localhost:11434",temperature=temperature)
    llm = OllamaLLM(cfg)
    
    # generate メソッドを system_message 引数付きで呼び出す
    generated_query_raw = llm.generate(
        prompt=query_gen_user_message_content,
        system_message=query_gen_system_message_content
    )

    generated_query = generated_query_raw.strip()
    
    final_keywords_list = []
    if generated_query:
        # ステップ1: よくある余計なテキストや構造を削除
        # 例: 「例: 」が残っている場合
        if "例: " in generated_query:
            generated_query = generated_query.split("例: ", 1)[-1].strip()
        # プロンプトの繰り返し
        if "生成するキーワード:" in generated_query:
            generated_query = generated_query.split("生成するキーワード:", 1)[-1].strip()
        # Markdownコードブロックを削除 (もしLLMがコードブロックを生成した場合)
        if "```" in generated_query:
            generated_query = generated_query.split("```")[0].strip()
        # 「**問題点**」や「**改善点**」のようなレビュー形式のヘッダーを削除
        if "**問題点**" in generated_query:
            generated_query = generated_query.split("**問題点**", 1)[0].strip()
        if "**改善点**" in generated_query:
            generated_query = generated_query.split("**改善点**", 1)[0].strip()
        if "**Solution Explanation**" in generated_query: # 連結成分のレビューヘッダーに対応
            generated_query = generated_query.split("**Solution Explanation**", 1)[0].strip()
        
        # ステップ2: 区切り文字を統一し、キーワード候補を抽出
        # 連続するスペース、改行、全角カンマ、ピリオド、数字リストなどをすべてカンマに置換
        temp_query = re.sub(r'\s+', ',', generated_query) # スペースや改行をカンマに
        temp_query = re.sub(r'、', ',', temp_query)      # 全角カンマ
        temp_query = re.sub(r'\.\s*\d+\.', ',', temp_query) # 「. 1.」のような数字リストをカンマに
        temp_query = re.sub(r'[^a-zA-Z0-9_,\-:]', ',', temp_query) # 許容しない文字をカンマに
        temp_query = re.sub(r',+', ',', temp_query)      # 連続するカンマを一つに

        # 抽出されたキーワードリスト
        candidate_keywords = [k.strip() for k in temp_query.split(',') if k.strip()]

        # ステップ3: 特定の汎用的な単語を除外（脱線キーワード対策）
        # 例: "コード", "C言語", "配列", "関数" などは汎用的すぎるため、より具体的なキーワードを優先
        # ただし、今回はLLMが脱線しているため、一旦除外せず全て含める
        
        # ステップ4: 最終的なキーワードリストを形成 (最大5つ)
        final_keywords_list = candidate_keywords[:5]

    # 最終的なクエリを生成
    if not final_keywords_list:
        # LLMがキーワードを生成できなかった場合の最終フォールバック
        logger.warning("LLM failed to extract specific keywords, falling back to general C keywords.")
        generated_query_for_retrieval = "C言語,メモリ管理,ポインタ,エラーハンドリング,命名規則,動的配列" # 一般的なキーワードを多めに
    else:
        generated_query_for_retrieval = ','.join(final_keywords_list)
        logger.info(f"Generated query: {generated_query_for_retrieval}")
            
    return {"generated_query": generated_query_for_retrieval}

def node_retrieve_checklist(state: ReviewState) -> Dict[str, Any]:
    """生成されたクエリを元にチェックリストを検索し、ヒットを正規化して返す。"""
    query = str(state.get("generated_query", "") or "")
    if not query: # 生成されたクエリがない場合のフォールバック
        program_text = str(state.get("program_text", "") or "")
        query = program_text[:300] # 前回のフォールバックロジックをここにも残す

    # LLMにクエリを生成させる分、より多めに取得して関連性のあるものを拾いやすくする
    results = query_checklists(query, n_results=15) or {} 
    
    docs = results.get("documents", [])
    hits = _normalize_hits(docs)
    logger.info(f"Checklist hits: {len(hits)} items based on query: '{query}'")
    return {"checklist_hits": hits}

def node_format_prompt(state: ReviewState) -> Dict[str, Any]:
    """チェックリストとプログラム抜粋から、レビュー用のプロンプトを生成。"""
    program_text = str(state.get("program_text", "") or "")
    hits = _normalize_hits(state.get("checklist_hits", []))

    program_excerpt = program_text[:MAX_PROGRAM_CHARS]
    
    # ★変更：検索されたチェックリスト項目を番号付きリストにする
    # LLMがどの項目を参照したか分かりやすくするため、プロンプト内で番号を指定させる
    numbered_checklist_items = []
    for i, item in enumerate(hits):
        numbered_checklist_items.append(f"[{i+1}] {item}")
    
    checklist_text = "\n\n".join(numbered_checklist_items)
    
    if len(checklist_text) > MAX_CHECKLIST_CHARS:
        checklist_text = checklist_text[:MAX_CHECKLIST_CHARS] + "\n...（チェックリストが長いため一部省略）"

    # 出力形式に番号付きチェックリストの参照を強制
    system_rules = (
     "あなたはプロフェッショナルなC言語のコードレビューアです。以下の**コードレビューチェックリストの項目を最優先し、厳密に適用して**、"
    "提示されたプログラムの品質・安全性・保守性を日本語で詳細に評価してください。\n"
    "- **最優先事項:** 必ず提供された**番号付きチェックリストの各項目**に基づいてレビューを行い、その項目に直接関連する指摘のみを行ってください。\n"
    "- レビューは、**各チェックリスト項目について、コードが満たしているか否か、具体的な理由と改善提案を含めて**記述してください。\n" # ここをシンプルに
    "- 全体として 600〜1200 文字程度で簡潔かつ網羅的にまとめてください。\n"
    "- チェックリストに記載がない項目については、一般的なベストプラクティスを考慮しても構いませんが、あくまでチェックリストが主軸です。\n"
    )

    prompt = (
        f"{system_rules}\n\n"
        f"---ここからチェックリストとプログラム---\n\n"
        f"【コードレビューチェックリスト】\n{checklist_text}\n\n"
        f"【レビュー対象C言語プログラム（抜粋）】\n{program_excerpt}\n"
        f"\n---ここまでチェックリストとプログラム---\n\n"
        f"上記のチェックリストとプログラムに基づき、レビュー結果をMarkdown形式で出力してください。"
    )
    return {"prompt": prompt}

def node_call_llm(state: ReviewState) -> Dict[str, Any]:
    """Ollama 経由の LLM（qwen3 既定）でレビュー文を生成。"""
    prompt = str(state.get("prompt", "") or "")
    model_name = str(state.get("model_name", "qwen3") or "qwen3")
    temperature = float(state.get("temperature", 0.0) or 0.0)

    cfg = OllamaConfig(
        model_name=model_name,
        base_url="http://localhost:11434",
        temperature=temperature)
    llm = OllamaLLM(cfg) 

    output = llm.generate(prompt)
    review_text = str(output or "").strip() or "(レビューが生成されませんでした)"
    return {"review": review_text}

def node_format_output(state: ReviewState) -> Dict[str, Any]:
    """UI で表示しやすい形式に整形。"""
    review = str(state.get("review", "(no review)") or "")
    final = f"## レビュー結果\n\n{review}"
    return {"final_review_text": final}


# -----------------------------
# グラフ組み立て
# -----------------------------
def build_agent_graph() -> Any:
    """
    LangGraph の StateGraph を構築し、直列パイプラインをコンパイルしたアプリを返す。
    使い方:
        app = build_agent_graph()
        result = app.invoke({"program_text": "...", "model_name": "qwen3", "temperature": 0.0})
        print(result["final_review_text"])
    """
    graph = StateGraph(ReviewState)

    graph.add_node("generate_query", node_generate_query) # 新しいノード
    graph.add_node("retrieve_checklist", node_retrieve_checklist)
    graph.add_node("format_prompt", node_format_prompt)
    graph.add_node("call_llm", node_call_llm)
    graph.add_node("format_output", node_format_output)

    graph.add_edge(START, "generate_query")             # まずクエリを生成
    graph.add_edge("generate_query", "retrieve_checklist") # 次に生成されたクエリで検索
    graph.add_edge("retrieve_checklist", "format_prompt")
    graph.add_edge("format_prompt", "call_llm")
    graph.add_edge("call_llm", "format_output")
    graph.add_edge("format_output", END)

    app = graph.compile()
    return app