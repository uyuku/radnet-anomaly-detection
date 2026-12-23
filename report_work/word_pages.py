"""
Page numbers of the headings, tables and figures of a Word file, taken from LibreOffice.

Optional. Word fills the page numbers of the lists when the file is opened. Other viewers show the stored
numbers, and this script supplies them. It runs in the Python that comes with LibreOffice:

    RADNET_OFFICE_PYTHON=/path/to/libreoffice/program/python  python report_work/build_final_report.py

Usage: word_pages.py report.docx   (prints {"bookmark": page} as JSON)
"""

import json
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path


def bookmark_pages(docx: Path) -> dict[str, int]:
    import uno
    from com.sun.star.beans import PropertyValue
    from com.sun.star.connection import NoConnectException

    program = Path(sys.executable).resolve().parent
    names = ("soffice.exe", "soffice", "soffice.bin")
    office = next((p for d in (program, program.parent / "program") for p in (d / n for n in names) if p.exists()), Path("soffice"))
    pipe = "radnet" + uuid.uuid4().hex
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profile:
        process = subprocess.Popen([
            str(office), "-env:UserInstallation=" + Path(profile).as_uri(), "--headless", "--norestore", f"--accept=pipe,name={pipe};urp;",
        ])
        try:
            resolver = uno.getComponentContext().ServiceManager.createInstance("com.sun.star.bridge.UnoUrlResolver")
            for attempt in range(120):
                try:
                    context = resolver.resolve(f"uno:pipe,name={pipe};urp;StarOffice.ComponentContext")
                    break
                except NoConnectException:
                    time.sleep(1)
            else:
                raise RuntimeError("LibreOffice did not start")
            desktop = context.ServiceManager.createInstanceWithContext("com.sun.star.frame.Desktop", context)
            document = desktop.loadComponentFromURL(docx.resolve().as_uri(), "_blank", 0, (PropertyValue("Hidden", 0, True, 0),))
            cursor = document.CurrentController.ViewCursor
            pages = {}
            for name in document.Bookmarks.ElementNames:
                if name.startswith("_Toc_"):
                    cursor.gotoRange(document.Bookmarks.getByName(name).Anchor.Start, False)
                    pages[name] = cursor.Page
            document.close(True)
            try:
                desktop.terminate()
            except Exception:  # the connection closes while LibreOffice ends
                pass
            process.wait(60)
            return pages
        finally:
            if process.poll() is None:
                process.kill()


if __name__ == "__main__":
    print(json.dumps(bookmark_pages(Path(sys.argv[1]))))
