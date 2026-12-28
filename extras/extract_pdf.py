"""Extract text, metadata and link targets from a PDF. Usage: extract_pdf.py <pdf> <out.txt>"""
import sys

from pypdf import PdfReader

pdf_path, out_path = sys.argv[1], sys.argv[2]
reader = PdfReader(pdf_path)

meta = reader.metadata or {}
print("pages:", len(reader.pages))
for key in ("/Title", "/Author", "/Creator", "/Producer", "/CreationDate", "/ModDate"):
    print(f"{key}: {meta.get(key)}")

links = []
parts = []
for number, page in enumerate(reader.pages, start=1):
    parts.append(f"===== page {number} =====\n{page.extract_text()}\n")
    for annot in page.get("/Annots") or []:
        obj = annot.get_object()
        action = obj.get("/A")
        if action is not None and "/URI" in action:
            links.append((number, str(action["/URI"])))

with open(out_path, "w", encoding="utf-8") as handle:
    handle.write("\n".join(parts))
    handle.write("\n===== link targets =====\n")
    for number, uri in links:
        handle.write(f"page {number}: {uri}\n")

print("characters written:", sum(len(p) for p in parts))
print("link targets:")
for number, uri in sorted(set(links)):
    print(f"  page {number}: {uri}")
