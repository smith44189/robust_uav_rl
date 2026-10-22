"""한글에서 변환한 PDF에서 각 목차 항목이 실린 쪽을 찾아 JSON으로 저장한다.

사용법: python measure_toc.py 보고서.pdf toc_pages.json
쪽번호는 본문 첫 쪽(제1장 서론)을 1쪽으로 센다.
"""

import json
import re
import sys

import pymupdf

from build_report import toc_entries


def norm(s):
    return re.sub(r"\s+", "", s)


def main():
    pdf, out = sys.argv[1], sys.argv[2]
    doc = pymupdf.open(pdf)
    pages = [norm(p.get_text()) for p in doc]
    entries = toc_entries()

    first = entries[0][1]
    # 표지(0쪽)와 목차 쪽에도 제목이 나오므로, 목차 이후에서 첫 장 제목을 찾는다.
    toc_idx = next(i for i, t in enumerate(pages) if "목차" in t)
    body_start = next(i for i in range(toc_idx + 1, len(pages))
                      if norm(first) in pages[i])

    result, cursor = {}, body_start
    for _, text in entries:
        key = norm(text)
        idx = next((i for i in range(cursor, len(pages)) if key in pages[i]), None)
        if idx is None:
            print("NOT FOUND:", text)
            continue
        result[text] = idx - body_start + 1
        cursor = idx

    # 꼬리말 쪽번호와 대조
    footer = {}
    for i in range(body_start, len(doc)):
        m = re.findall(r"-\s*(\d+)\s*-", doc[i].get_text())
        footer[i - body_start + 1] = m[-1] if m else None
    print("pdf pages:", len(doc), "| body starts at pdf page", body_start + 1)
    print("footer labels:", footer)
    for k, v in result.items():
        print(f"{v:>3}  {k}")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
