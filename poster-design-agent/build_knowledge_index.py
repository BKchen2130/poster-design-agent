"""
build_knowledge_index.py —— 建设计知识文本库（用于“风格溯源”）

和课件里“音乐史整书 RAG”是同一套流程，只是切块方式不同：
  - .md 文件：每个“## 二级标题”下的内容是一块（一个风格词条 = 一块，不会把一条介绍拦腰截断）；
             某个词条特别长时，才按 chunk_size / overlap 再细分
  - .txt 文件：按 chunk_size / overlap 切块（优先在段落边界切）

用法：
  python build_knowledge_index.py --dry-run     # 只看切块结果
  python build_knowledge_index.py               # 建库 → poster_index/_knowledge/
"""
from __future__ import annotations

import argparse
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import rag_core as rc


def split_long(text: str, size: int, overlap: int) -> List[str]:
    """先按段落累加；单个段落超长才硬切。相邻块保留 overlap 个字的重叠。"""
    text = text.strip()
    if len(text) <= size:
        return [text] if text else []
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    pieces: List[str] = []
    for p in paras:
        if len(p) <= size:
            pieces.append(p)
        else:
            step = max(1, size - overlap)
            pieces.extend(p[i:i + size] for i in range(0, len(p), step))
    chunks: List[str] = []
    cur = ""
    for p in pieces:
        if cur and len(cur) + len(p) + 1 > size:
            chunks.append(cur)
            cur = (cur[-overlap:] + "\n" if overlap else "") + p
        else:
            cur = f"{cur}\n{p}" if cur else p
    if cur:
        chunks.append(cur)
    return chunks


def sections_from_markdown(text: str, default_heading: str) -> List[tuple[str, str]]:
    """按 '## ' 切成 (标题, 内容)。'# ' 一级标题当作文件标题，不单独成块。"""
    sections: List[tuple[str, str]] = []
    heading, buf = None, []
    doc_title = default_heading
    for line in text.splitlines():
        if line.startswith("# ") and not line.startswith("## "):
            doc_title = line[2:].strip() or default_heading
            continue
        if line.startswith("## "):
            if buf and "".join(buf).strip():
                sections.append((heading or doc_title, "\n".join(buf)))
            heading, buf = line[3:].strip(), []
        else:
            buf.append(line)
    if buf and "".join(buf).strip():
        sections.append((heading or doc_title, "\n".join(buf)))
    return sections


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="建设计知识文本库")
    ap.add_argument("--src", type=Path, default=rc.KNOWLEDGE_DATA_DIR, help="资料目录（.md / .txt）")
    ap.add_argument("--index-dir", type=Path, default=rc.KNOWLEDGE_INDEX_DIR)
    ap.add_argument("--chunk-size", type=int, default=800, help="每块最多字数（默认 800）")
    ap.add_argument("--overlap", type=int, default=100, help="相邻块重叠字数（默认 100）")
    ap.add_argument("--dry-run", action="store_true", help="只打印切块结果，不计算向量")
    args = ap.parse_args(argv)

    files = sorted(p for p in args.src.rglob("*") if p.suffix.lower() in {".md", ".txt"} and p.is_file()
                   and not p.name.startswith((".", "_")))
    if not files:
        print(f"✗ {args.src} 里没有 .md / .txt 资料")
        return 1

    records: List[Dict[str, str]] = []
    for f in files:
        text = f.read_text(encoding="utf-8")
        text = re.sub(r"<!--.*?-->", "", text, flags=re.S)   # HTML 注释是写给自己看的备注，不入库
        if f.suffix.lower() == ".md":
            sections = sections_from_markdown(text, f.stem)
        else:
            sections = [(f.stem, text)]
        for heading, body in sections:
            for j, chunk in enumerate(split_long(body, args.chunk_size, args.overlap)):
                records.append({
                    "id": f"k_{len(records):04d}",
                    "source": rc.rel_to_project(f),
                    "heading": heading,
                    "part": j,
                    "text": chunk,
                    # 把标题拼进被向量化的文字里，查“瑞士风格”时更容易命中对应词条
                    "embed_text": f"【{heading}】{chunk}",
                })

    print(f"▶ {len(files)} 个文件切成 {len(records)} 块")
    for r in records:
        preview = r["text"].replace("\n", " ")[:40]
        print(f"  {r['id']} | {r['heading']} #{r['part']} | {len(r['text'])} 字 | {preview}…")
    if args.dry_run:
        print("\n检查完毕（没有调用任何模型）。")
        return 0

    try:
        emb = rc.get_text_embedder()
    except rc.SetupError as exc:
        print(f"✗ {exc}")
        return 2
    vecs = emb.embed([r["embed_text"] for r in records])
    meta = {
        "built_at": datetime.now().isoformat(timespec="seconds"),
        "count": len(records),
        "text_model": emb.model_name,
        "text_dim": int(vecs.shape[1]),
        "chunk_size": args.chunk_size,
        "overlap": args.overlap,
        "sources": [rc.rel_to_project(f) for f in files],
    }
    rc.save_index(args.index_dir, records, {"text_vecs": vecs}, meta)
    print(f"✓ 知识库建好：{args.index_dir}（{len(records)} 块，{vecs.shape[1]} 维）")
    print('  下一步：python poster_rag_tools.py knowledge "瑞士国际主义风格有什么特点"')
    return 0


if __name__ == "__main__":
    sys.exit(main())
