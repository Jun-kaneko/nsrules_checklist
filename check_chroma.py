# check_chroma.py
import chromadb
import logging
import os
from ingestion import IngestConfig # IngestConfig をインポートしてChromaDBパスを合わせる

# logging.basicConfig を設定しておくと、ChromaDBの内部ログなども見られて便利
logging.basicConfig(level=logging.INFO, 
                    format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# ingestion.py と同じ設定を使用
cfg = IngestConfig()

def check_collection_contents(collection_name: str, chroma_dir: str):
    try:
        client = chromadb.PersistentClient(path=chroma_dir)
        
        # コレクションが存在するか確認
        collection_names = client.list_collections()
        if not any(c.name == collection_name for c in collection_names):
            logger.warning(f"コレクション '{collection_name}' が見つかりません。")
            print(f"利用可能なコレクション: {[c.name for c in collection_names]}")
            return

        collection = client.get_collection(name=collection_name)
        
        # コレクションのカウントを確認
        count = collection.count()
        print(f"コレクション '{collection_name}' には {count} 個のドキュメントが登録されています。")

        if count == 0:
            logger.info("ドキュメントが登録されていません。")
            return

        # 登録されているドキュメントの一部をフェッチして表示
        # 全件フェッチはメモリを大量に消費する可能性があるので、最初の数件に制限
        limit = 5
        results = collection.get(
            ids=None,  # 全てのID
            where=None, # フィルターなし
            limit=limit,
            include=['documents', 'metadatas'] # ドキュメント本体とメタデータを取得
        )

        print(f"\nコレクション '{collection_name}' の最初の {len(results['documents'])} 件のドキュメント:")
        for i in range(len(results['documents'])):
            print(f"--- ドキュメント {i+1} ---")
            print(f"ID: {results['ids'][i]}")
            print(f"内容 (抜粋): {results['documents'][i][:200]}...") # 長いので抜粋
            print(f"メタデータ: {results['metadatas'][i]}")
            print("--------------------")

    except Exception as e:
        logger.error(f"ChromaDBの確認中にエラーが発生しました: {e}")
        print(f"エラー: {e}")

if __name__ == "__main__":
    # ChromaDBのデータディレクトリが存在するか確認
    if not os.path.exists(cfg.chroma_dir):
        print(f"ChromaDBデータディレクトリ '{cfg.chroma_dir}' が存在しません。先にチェックリストを登録してください。")
    else:
        print(f"ChromaDBデータディレクトリ: {os.path.abspath(cfg.chroma_dir)}")
        check_collection_contents(cfg.collection_name, cfg.chroma_dir)