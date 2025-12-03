# test_agent.py

import logging
import sys

# ログ設定
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout) # ターミナルに強制的に表示
    ]
)

logger = logging.getLogger(__name__)

def run_agent_test():
    """
    agent_graph.py の build_agent_graph を直接呼び出してテストする。
    """
    try:
        logger.info("--- エージェント単体テスト開始 ---")
        
        # レビュー対象のダミープログラムテキスト
        sample_program_text = """
        #include <stdio.h>
        #include <stdlib.h>

        void main() {
            int *ptr;
            ptr = (int*)malloc(5 * sizeof(int));
            if (ptr == NULL) {
                printf("Memory not allocated.\\n");
                exit(0);
            }
            
            // free忘れ
            // free(ptr);
        }
        """

        # 使用するモデル名
        # ★★★ ここでテストしたいモデルを指定してください ★★★
        target_model = "llama3.2" 
        # target_model = "qwen3" # こちらで試す場合は上の行をコメントアウト

        logger.info(f"使用モデル: {target_model}")
        
        logger.info("agent_graph.pyからbuild_agent_graphをインポートします...")
        from agent_graph import build_agent_graph
        
        logger.info("エージェントグラフを構築します...")
        agent_graph = build_agent_graph()
        
        logger.info("エージェントグラフの実行(invoke)を開始します。これには時間がかかる場合があります...")
        
        input_data = {
            "program_text": sample_program_text,
            "model_name": target_model
        }
        
        # エージェント実行
        result = agent_graph.invoke(input_data)
        
        logger.info("--- エージェントテスト成功 ---")
        print("\n============= 最終レビュー結果 =============")
        print(result.get("final_review_text"))
        print("==========================================")
        
    except Exception as e:
        logger.error("--- エージェントテスト中にエラーが発生しました ---", exc_info=True)

if __name__ == '__main__':
    run_agent_test()