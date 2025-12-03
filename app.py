
import gradio as gr
import logging
from pathlib import Path
from typing import Union

from ingestion import ingest_checklist_pdf, extract_text_from_pdf
from agent_graph import build_agent_graph

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

# Build agent once
try:
    AGENT_GRAPH = build_agent_graph()
    logger.warning(f"app.py AGENT_GRAPH : {AGENT_GRAPH}")
except Exception as e:
    # 初期化失敗時も UI を立ち上げ、明示メッセージを返す
    AGENT_GRAPH = None
    INIT_ERROR = f"エージェント初期化に失敗しました: {e}"
else:
    INIT_ERROR = None


def _ensure_pdf_path(file_obj: Union[str, Path, "gr.FileData"]) -> Path:
    """
    gr.File は Gradio バージョン/設定により
    - 文字列パス
    - Path
    - 一時ファイルオブジェクト（.name / .path を持つ）
    などになることがあるため、Path に正規化。
    """
    if file_obj is None:
        raise ValueError("ファイルが選択されていません。")

    if isinstance(file_obj, (str, Path)):
        return Path(file_obj)

    # Gradio の FileData: .name（表示名）と .path（実体）を持つことが多い
    path = getattr(file_obj, "path", None) or getattr(file_obj, "name", None)
    if path is None:
        # 最悪の場合は、.read() して一時ファイルに保存する実装もあり得る
        raise ValueError("ファイルパスを解決できませんでした。")
    return Path(path)


def ingest_checklist(file):
    if file is None:
        return "ファイルが選択されていません"
    try:
        path = _ensure_pdf_path(file)
        count = ingest_checklist_pdf(path)
        return f"{count} チャンクをチェックリストとして登録しました。"
    except Exception as e:
        return f"登録に失敗しました: {e}"


def run_review(program_file, model_name="llama3.2"):
    if INIT_ERROR:
        return f"(初期化エラー) {INIT_ERROR}"
    if AGENT_GRAPH is None:
        return "(内部エラー) エージェントが利用できません。"

    if program_file is None:
        return "レビュー対象のプログラムが未選択です"

    try:
        program_path = _ensure_pdf_path(program_file)
        program_text = extract_text_from_pdf(program_path)
    except Exception as e:
        return f"PDF の読み取りに失敗しました: {e}"

    try:
        input_data = {"program_text": program_text, "model_name": model_name}
        out = AGENT_GRAPH.invoke(input_data)

        # dict で返るケースと str で返るケース双方に対応
        if isinstance(out, dict):
            return out.get("final_review_text") or out.get("output") or "(レビュー結果がありません)"
        return str(out)
    except Exception as e:
        return f"レビュー実行でエラー: {e}"


def main():
    logging.basicConfig()
    with gr.Blocks() as demo:
        gr.Markdown("# プログラム自動レビュー (LangGraph + ChromaDB + Ollama)")

        with gr.Row():
            with gr.Column():
                gr.Markdown("## チェックリストの登録")
                checklist_upload = gr.File(
                    label="チェックリスト PDF をアップロード",
                    file_types=[".pdf"]
                )
                ingest_btn = gr.Button("登録")
                ingest_output = gr.Textbox(label="登録結果")

            with gr.Column():
                gr.Markdown("## プログラムのレビュー")
                program_upload = gr.File(
                    label="レビューしたいプログラム (PDF)",
                    file_types=[".pdf"]
                )
                model_select = gr.Dropdown(
                    choices=["gpt-oss", "llama3.2", "gemma:2b", "gemma", "qwen3"],
                    value="llama3.2",
                    label="使用する LLM モデル"
                )
                review_btn = gr.Button("レビュー実行")
                review_output = gr.Textbox(label="レビュー結果", lines=20)

        ingest_btn.click(fn=ingest_checklist, inputs=checklist_upload, outputs=ingest_output)
        review_btn.click(fn=run_review, inputs=[program_upload, model_select], outputs=review_output)

    demo.launch(server_name="0.0.0.0", server_port=7860, debug=True)

if __name__ == '__main__':
    main()