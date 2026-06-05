import re
from pathlib import Path

html = Path(r"C:\Users\Yuyan\Desktop\my-blog\public\2026\06\02\linear-attention\index.html").read_text(encoding="utf-8")

# Raw $$ paragraphs that failed to render as MathJax
raw = re.findall(r"<p>\$\$(.*?)\$\$</p>", html, re.DOTALL)
print("raw $$ paragraphs:", len(raw))
for i, b in enumerate(raw[:15]):
    t = re.sub(r"<br\s*/?>", "\n", b)
    t = re.sub(r"<[^>]+>", "", t)
    print(f"--- {i+1} ---")
    print(t[:120].replace("\n", " | "))

# Count mjx display math
mjx = len(re.findall(r'<mjx-container[^>]*display="true"', html))
print("\nmjx display blocks:", mjx)
print("total rendered-ish blocks:", len(raw) + mjx)
