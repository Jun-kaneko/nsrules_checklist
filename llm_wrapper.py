from __future__ import annotations
from typing import Optional, Any, Dict, Union
from dataclasses import dataclass
import logging

from langchain_community.llms import Ollama as OllamaLLMCore
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage, BaseMessage

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

@dataclass
class OllamaConfig:
    model_name: str = "qwen3"
    temperature: float = 0.0
    base_url: Optional[str] = "http://localhost:11434"
    top_p: Optional[float] = None
    num_ctx: Optional[int] = 500       # コンテキスト長
    num_predict: Optional[int] = 2000  # 生成トークン上限
    stop: Optional[list[str]] = None
    request_timeout: Optional[float] = 3600
    max_retries: int = 1      

class OllamaLLM:
    """
    使用例:
        llm = OllamaLLM(OllamaConfig(model_name="qwen2.5:7b", temperature=0.2))
        text = llm.generate("弥彦の紅葉の見頃は？50文字で。")
        print(text)
    """

    def __init__(self, config: OllamaConfig):
       self.config = config
       self.llm: Union[OllamaLLMCore, ChatOpenAI] = self._init_ollama_or_fallback()

    # def __init__(self, config: OllamaConfig):
    #     self.config = config
    #     # ★Ollamaへの接続をスキップして、直接OpenAIを試す★
    #     try:
    #         chat = ChatOpenAI(
    #             model="gpt-4o-mini", 
    #             temperature=self.config.temperature,
    #             max_retries=self.config.max_retries,
    #             timeout=self.config.request_timeout,
    #         )
    #         self.llm = chat
    #         logger.info("Initialized with OpenAI Chat model directly.") # ログを追加
    #     except Exception as e:


    #         raise RuntimeError(f"OpenAI LLM 初期化に失敗しました: {e}") from e

    def _init_ollama_or_fallback(self) -> Union[OllamaLLMCore, ChatOpenAI]:
        kwargs: Dict[str, Any] = {
            "model": self.config.model_name,
            "temperature": self.config.temperature,
        }
        if self.config.base_url:
            kwargs["base_url"] = self.config.base_url
        if self.config.top_p is not None:
            kwargs["top_p"] = self.config.top_p
        if self.config.num_ctx is not None:
            kwargs["num_ctx"] = self.config.num_ctx
        if self.config.num_predict is not None:
            kwargs["num_predict"] = self.config.num_predict
        if self.config.stop:
            kwargs["stop"] = self.config.stop
        if self.config.request_timeout:
            kwargs["timeout"] = self.config.request_timeout

        # 1st: Ollama
        try:
            return OllamaLLMCore(**kwargs)
        except Exception as ollama_err:
            # 2nd: OpenAI Chat
            try:
                # OpenAI 側の再試行やタイムアウトは環境変数や init 引数で制御可能
                chat = ChatOpenAI(
                    model="gpt-4o-mini",
                    temperature=self.config.temperature,
                    max_retries=self.config.max_retries,
                    timeout=self.config.request_timeout,
                )
                return chat
            except Exception as openai_err:
                # いずれも失敗した場合のみ raise
                raise RuntimeError(
                    "LLM 初期化に失敗しました。"
                    f" [Ollama: {type(ollama_err).__name__}: {ollama_err}] "
                    f" [OpenAI: {type(openai_err).__name__}: {openai_err}]"
                ) from openai_err

    def _is_chat_model(self) -> bool:
        return isinstance(self.llm, ChatOpenAI)
    
    def generate(self, prompt: str, system_message: Optional[str] = None) -> str: # system_message引数を追加
        """
        単純なテキストプロンプトを渡して応答テキスト（str）を返す。
        Chat モデルの場合は HumanMessage に変換して安全に呼び出す。
        """
        messages: list[BaseMessage] = []
        if system_message:
            messages.append(SystemMessage(content=system_message))
        messages.append(HumanMessage(content=prompt))

        if self._is_chat_model():
            # ChatOpenAI は messages ベースの方が安定
            out = self.llm.invoke(messages) # ここで system_message も渡す
            # out は AIMessage の想定
            text = getattr(out, "content", None) or str(out)
            return text.strip()
        else:
            # Ollama (LLM) は str 入力でOK
            # SystemMessageがある場合、Ollama (LLM) は SystemMessage を受け付けないので、
            # SystemMessageとHumanMessageを結合してプロンプトとして渡す
            combined_prompt = "\n".join([m.content for m in messages])
            out = self.llm.invoke(combined_prompt)
            return str(out).strip()

    # chat メッセージ対応が必要ならこちらを使う
    def chat(self, messages: list[BaseMessage]) -> BaseMessage:
        return self.llm.invoke(messages)
