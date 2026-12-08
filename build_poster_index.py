"""
build_poster_index.py —— 建海报图库

流程（对应课件第 26 页的“读取 → 切块 → 向量化 → 存库”，按海报做了调整）：
  1. 读取：扫描 datasets/posters/<库名>/ 下的图片，子文件夹名就是“类别”；
           同目录的 posters.csv 提供设计师、年份、出处等元数据
  2. 不切块：一张海报 = 一条记录（切成小块会破坏构图）
  3. 建档案：代码算主色/画幅/冷暖 + 看图模型解构“风格档案”（有缓存）
  4. 向量化：每张海报两个向量 —— Chinese-CLIP 图像向量 + 档案文字的文本向量
  5. 存库：poster_index/<库名>/records.json + image_vecs.npy + text_vecs.npy + meta.json

常用命令：
  python build_poster_index.py --library mine --dry-run     # 先检查文件夹和 CSV，不调任何模型
  python build_poster_index.py --library mine --limit 5     # 先拿 5 张试跑
  python build_poster_index.py --library mine               # 正式建库
  python build_poster_index.py --library mine --no-llm --no-text-vec   # 纯本地：只算图像向量
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

import rag_core as rc


def scan_images(data_dir: Path) -> List[Path]:
    files = []
    for p in sorted(data_dir.rglob("*")):
        rel_parts = p.relative_to(data_dir).parts
        if any(part.startswith((".", "_")) for part in rel_parts):
            continue   # 跳过隐藏文件和以 _ 开头的文件夹（可用来放暂不入库的图）
        if p.is_file() and p.suffix.lower() in rc.IMAGE_EXTS:
            files.append(p)
    return files


def load_csv_map(data_dir: Path) -> tuple[Dict[str, Dict[str, str]], List[Dict[str, str]]]:
    """posters.csv 的 file 列可以写相对路径（展览/0042.jpg）或只写文件名（0042.jpg）。"""
    csv_path = data_dir / "posters.csv"
    if not csv_path.exists():
        return {}, []
    rows = rc.read_csv_any(csv_path)
    mapping: Dict[str, Dict[str, str]] = {}
    for row in rows:
        key = row.get("file", "").replace("\\", "/").strip("/")
        if key:
            mapping[key] = row
    return mapping, rows


def match_csv(rel: str, name: str, mapping: Dict[str, Dict[str, str]]) -> Optional[Dict[str, str]]:
    return mapping.get(rel) or mapping.get(name)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="建海报图库（多模态 RAG）")
    ap.add_argument("--library", default="mine", help="库名 = datasets/posters/ 下的文件夹名（默认 mine）")
    ap.add_argument("--data-dir", type=Path, help="图片目录（默认 datasets/posters/<库名>）")
    ap.add_argument("--index-dir", type=Path, help="索引输出目录（默认 poster_index/<库名>）")
    ap.add_argument("--dry-run", action="store_true", help="只检查文件和 CSV、计算主色，不调用任何模型")
    ap.add_argument("--check-env", action="store_true", help="只检查当前 Python 依赖与密钥是否已设置，不下载模型或调用 API")
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 张（试跑用）")
    ap.add_argument("--workers", type=int, default=4, help="并发调用看图模型的线程数（默认 4）")
    ap.add_argument("--no-llm", action="store_true", help="不调用看图模型（已有缓存的档案仍会使用）")
    ap.add_argument("--no-text-vec", action="store_true", help="不计算文本向量（检索时只用图像向量）")
    ap.add_argument("--vision-model", default=None, help="覆盖 .env 里的 VISION_MODEL")
    args = ap.parse_args(argv)
    needs_api = not (args.no_llm and args.no_text_vec)
    if args.check_env:
        print(f"Python {sys.version.split()[0]} · {sys.executable}")
        try:
            rc.check_runtime(api=needs_api, key=False)
        except rc.SetupError as exc:
            print(f"✗ {exc}")
            return 2
        print("✓ 建库依赖导入成功。此次未下载模型、调用 API 或写入索引。")
        if needs_api:
            print("密钥已设置，尚未验证有效性。" if rc.env("OPENAI_API_KEY") else
                  "尚未设置 API Key。在线建库前请在「设置」中选择服务商，填入密钥并保存。")
        return 0

    data_dir = args.data_dir or (rc.POSTER_DATA_DIR / args.library)
    index_dir = args.index_dir or (rc.INDEX_DIR / args.library)
    vision_model = args.vision_model or rc.VISION_MODEL
    if not data_dir.exists():
        print(f"✗ 找不到图片目录：{data_dir}")
        return 1

    # ---------- 1. 读取 ----------
    files = scan_images(data_dir)
    if args.limit:
        files = files[:args.limit]
    if not files:
        print(f"✗ {data_dir} 里没有图片（支持 {', '.join(sorted(rc.IMAGE_EXTS))}）")
        return 1
    csv_map, csv_rows = load_csv_map(data_dir)
    print(f"▶ 库「{args.library}」：{len(files)} 张图片，posters.csv {len(csv_rows)} 行")

    items: List[Dict[str, Any]] = []
    seen_sha: Dict[str, str] = {}
    used_csv_keys = set()
    for i, path in enumerate(files, 1):
        rel = path.relative_to(data_dir).as_posix()
        parts = Path(rel).parts
        category = parts[0] if len(parts) > 1 else "未分类"
        try:
            sha1 = rc.file_sha1(path)
            img = rc.load_image(path)
        except Exception as e:  # noqa: BLE001
            print(f"  ✗ 读不了 {rel}：{e}")
            continue
        if sha1 in seen_sha:
            print(f"  ⚠ {rel} 与 {seen_sha[sha1]} 是同一张图，已跳过")
            continue
        seen_sha[sha1] = rel
        row = match_csv(rel, path.name, csv_map)
        if row:
            used_csv_keys.add(row.get("file", "").replace("\\", "/").strip("/"))
        w, h = img.size
        pal = rc.extract_palette(img)
        items.append(dict(path=path, rel=rel, category=category, sha1=sha1, w=w, h=h,
                          aspect=rc.aspect_label(w, h), palette_info=pal, csv=row or {}))
        if i % 25 == 0:
            print(f"  已读取 {i}/{len(files)}")

    no_csv = [it["rel"] for it in items if not it["csv"]]
    unmatched_rows = [k for k in csv_map if k not in used_csv_keys]

    # ---------- dry-run：只打印检查结果 ----------
    if args.dry_run:
        print("\n文件 | 类别 | 画幅 | 冷暖 | 主色 | CSV")
        for it in items:
            pal = it["palette_info"]
            colors = " ".join(c["hex"] for c in pal["palette"][:3])
            print(f"{it['rel']} | {it['category']} | {it['aspect']} | {pal['temperature']} | {colors} | "
                  f"{'✓' if it['csv'] else '—'}")
        print(f"\n类别分布：{dict(Counter(it['category'] for it in items))}")
        print(f"画幅分布：{dict(Counter(it['aspect'] for it in items))}")
        if no_csv:
            print(f"⚠ {len(no_csv)} 张图在 posters.csv 里没有登记（出处会显示为“未登记”），例如：{no_csv[:5]}")
        if unmatched_rows:
            print(f"⚠ posters.csv 里有 {len(unmatched_rows)} 行对不上图片，检查文件名：{unmatched_rows[:5]}")
        print("\n文件检查完毕。未调用模型，也未建立索引。正式建库前可运行 python build_poster_index.py --check-env。")
        return 0

    # 先确认依赖与本地模型可用，再把图片交给在线服务，避免中途才发现缺少 CLIP。
    try:
        rc.check_runtime(api=needs_api)
    except rc.SetupError as exc:
        print(f"✗ {exc}")
        return 2
    print(f"▶ 加载图像模型 {rc.IMAGE_EMBED_MODEL}（首次运行需联网下载权重）", flush=True)
    try:
        img_emb = rc.get_image_embedder()
    except Exception as exc:
        print(f"✗ 本地图像模型未能加载（{type(exc).__name__}）。请确认 Hugging Face 可访问或权重已缓存。")
        print(str(exc)[:600])
        return 1

    # ---------- 2. 风格档案 ----------
    failures: List[str] = []
    profiles: Dict[str, Dict[str, Any]] = {}
    n_cached = n_new = 0
    if args.no_llm:
        for it in items:
            cp = rc.profile_cache_path(it["sha1"], vision_model)
            if cp.exists():
                profiles[it["sha1"]] = json.loads(cp.read_text(encoding="utf-8"))
                n_cached += 1
        print(f"▶ 跳过看图模型（--no-llm），使用已有缓存档案 {n_cached} 份")
    else:
        client = rc.get_llm_client()
        print(f"▶ 生成风格档案（模型 {vision_model}，{args.workers} 线程，已解构过的直接读缓存）")
        t0 = time.time()

        def work(it):
            img = rc.load_image(it["path"])
            return rc.cached_profile(client, img, it["sha1"], it["palette_info"], model=vision_model)

        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futures = {pool.submit(work, it): it for it in items}
            for done, fut in enumerate(as_completed(futures), 1):
                it = futures[fut]
                try:
                    prof, from_cache = fut.result()
                    profiles[it["sha1"]] = prof
                    n_cached += from_cache
                    n_new += (not from_cache)
                    tag = "缓存" if from_cache else "新解构"
                    print(f"  [{done}/{len(items)}] {it['rel']} ✓ {tag}", flush=True)
                except Exception as e:  # noqa: BLE001
                    failures.append(it["rel"])
                    print(f"  [{done}/{len(items)}] {it['rel']} ✗ {e}", flush=True)
        print(f"  新解构 {n_new} 张，读缓存 {n_cached} 张，失败 {len(failures)} 张，用时 {time.time() - t0:.0f}s")

    # ---------- 3. 组装记录 ----------
    records: List[Dict[str, Any]] = []
    for it in items:
        prof = profiles.get(it["sha1"], {})
        pal = it["palette_info"]
        row = it["csv"]
        records.append({
            "id": f"{args.library}_{it['sha1'][:10]}",
            "library": args.library,
            "file": it["rel"],
            "asset_path": rc.rel_to_project(it["path"]),
            "category": it["category"],
            "title": row.get("title", ""),
            "designer": row.get("designer", ""),
            "year": row.get("year", ""),
            "source": row.get("source", ""),
            "notes": row.get("notes", ""),
            "width": it["w"], "height": it["h"], "aspect": it["aspect"],
            "palette": pal["palette"], "temperature": pal["temperature"],
            "brightness": pal["brightness"], "saturation": pal["saturation"],
            "profile": prof,
            "searchable_text": rc.build_searchable_text(prof, pal, it["category"], row),
            "sha1": it["sha1"],
        })

    # ---------- 4. 向量化 ----------
    print(f"▶ 计算图像向量（{rc.IMAGE_EMBED_MODEL}）")
    t0 = time.time()
    chunks = []
    paths = [it["path"] for it in items]
    for i in range(0, len(paths), 32):
        chunks.append(img_emb.embed_images(paths[i:i + 32]))
        print(f"  {min(i + 32, len(paths))}/{len(paths)}", flush=True)
    image_vecs = np.concatenate(chunks)
    print(f"  图像向量 {image_vecs.shape}，用时 {time.time() - t0:.0f}s")

    text_vecs = None
    text_model = None
    if not args.no_text_vec:
        txt_emb = rc.get_text_embedder()
        print(f"▶ 计算文本向量（{txt_emb.model_name}）")
        text_vecs = txt_emb.embed([r["searchable_text"] for r in records])
        text_model = txt_emb.model_name
        print(f"  文本向量 {text_vecs.shape}")

    # ---------- 5. 存库 ----------
    meta = {
        "library": args.library,
        "built_at": datetime.now().isoformat(timespec="seconds"),
        "count": len(records),
        "image_model": img_emb.model_name,
        "image_dim": int(image_vecs.shape[1]),
        "text_model": text_model,
        "text_dim": int(text_vecs.shape[1]) if text_vecs is not None else None,
        "vision_model": None if args.no_llm else vision_model,
        "profile_schema": rc.PROFILE_SCHEMA_VERSION,
        "categories": dict(Counter(r["category"] for r in records)),
        "aspects": dict(Counter(r["aspect"] for r in records)),
        "temperatures": dict(Counter(r["temperature"] for r in records)),
        "profiled": sum(1 for r in records if r["profile"]),
        "profile_failures": failures,
    }
    rc.save_index(index_dir, records, {"image_vecs": image_vecs, "text_vecs": text_vecs}, meta)

    print(f"\n✓ 建库完成：{index_dir}")
    print(f"  {len(records)} 条记录，{meta['profiled']} 条有风格档案；类别 {meta['categories']}")
    if failures:
        print(f"  ⚠ {len(failures)} 张档案生成失败（已用类别/主色兜底，可稍后重跑补齐）：{failures[:5]}")
    if no_csv:
        print(f"  ⚠ {len(no_csv)} 张没在 posters.csv 登记出处")
    print("  下一步：python poster_rag_tools.py search --text \"大面积留白的展览海报\"")
    return 0


if __name__ == "__main__":
    sys.exit(main())
