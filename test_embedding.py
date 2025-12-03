# test_embedding.py

import logging

# まずはログ設定をしっかり行い、全ての情報を表示させる
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler()  # ターミナルにログを強制的に表示
    ]
)

logger = logging.getLogger(__name__)

def run_test():
    """
    ingestion.py の query_checklists 関数を直接呼び出してテストする。
    """
    try:
        logger.info("--- テスト開始 ---")
        logger.info("ingestionモジュールをインポートします...")
        
        # ★ここで ingestion.py が読み込まれ、get_embeddings() も内部で呼ばれる
        from ingestion import query_checklists
        
        logger.info("インポート成功。query_checklists関数を実行します...")
        
        # データベースに対してダミーの検索クエリを実行
        results = query_checklists("C言語のポインタについて", n_results=1)
        
        logger.info("--- テスト成功 ---")
        logger.info("データベースからの検索結果:")
        print(results) # 検索結果を画面に表示
        
    except Exception as e:
        logger.error("--- テスト中にエラーが発生しました ---", exc_info=True)
        # exc_info=True を付けると、Tracebackがログに自動的に記録される

if __name__ == '__main__':
    run_test()