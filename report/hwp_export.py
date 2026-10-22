"""한글(HWP) 자동화로 .docx를 열어 PDF·HWP로 저장한다.

사용법: python hwp_export.py 입력.docx 출력.pdf [출력.hwp]
한글이 응답하지 않으면 제한 시간 뒤 종료 코드 2로 끝난다.
"""

import os
import sys
import threading
import traceback

import pythoncom
import win32com.client as win32


def main():
    src = os.path.abspath(sys.argv[1])
    outs = [(os.path.abspath(sys.argv[2]), "PDF")]
    if len(sys.argv) > 3:
        outs.append((os.path.abspath(sys.argv[3]), "HWP"))
    result = {}

    def work():
        pythoncom.CoInitialize()
        hwp = None
        try:
            hwp = win32.Dispatch("HWPFrame.HwpObject")
            try:
                hwp.XHwpWindows.Item(0).Visible = False
            except Exception:
                pass
            # Explicit import avoids routing DOCX to Hanword in Hancom 2024.
            input_format = "OOXML" if src.lower().endswith(".docx") else ""
            result["open"] = bool(hwp.Open(src, input_format, "forceopen:true"))
            result["pages"] = int(hwp.PageCount)
            for path, fmt in outs:
                if os.path.exists(path):
                    os.remove(path)
                result[fmt] = bool(hwp.SaveAs(path, fmt, ""))
        except Exception:
            result["error"] = traceback.format_exc()
        finally:
            if hwp is not None:
                try:
                    hwp.Clear(1)
                    hwp.Quit()
                except Exception:
                    pass

    th = threading.Thread(target=work, daemon=True)
    th.start()
    th.join(timeout=180)
    if th.is_alive():
        print("HWP did not respond (timeout)")
        sys.exit(2)
    print(result)
    if "error" in result or not result.get("open"):
        sys.exit(1)


if __name__ == "__main__":
    main()
