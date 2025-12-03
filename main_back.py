from ingestion import ingest_checklist_pdf, query_checklists
from llm_wrapper import test_generate_smoke

if __name__ == "__main__":
    # pdf_path = "/home/antsgomarching/nsrules/checklist_001/CodeRevChkList_J.pdf"
    # count = ingest_checklist_pdf(pdf_path, metadata={"category": "QA-checklist", "version": "2025-11-14"})
    # print(f"Ingested chunks: {count}")

    # res = query_checklists("ファイル名の規定は正しいか?")
    # for doc, meta, dist, id_ in zip(res.get("documents", [[]])[0],
    #                                  res.get("metadatas", [[]])[0],
    #                                  res.get("distances", [[]])[0],
    #                                  res.get("ids", [[]])[0]):
    #     print(f"[{dist:.4f}] {id_} | {meta}")
    #     print(doc[:200].replace("\n", " "), "...\n")

    test_generate_smoke()

