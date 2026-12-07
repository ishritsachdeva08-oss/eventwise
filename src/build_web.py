"""Inject outputs/model_export.json into web/template.html -> web/index.html (single self-contained file)."""
import json
from pathlib import Path
root = Path(__file__).resolve().parent.parent
model = (root / "outputs" / "model_export.json").read_text(encoding="utf-8")
html = (root / "web" / "template.html").read_text(encoding="utf-8").replace("/*MODEL*/", model)
(root / "web" / "index.html").write_text(html, encoding="utf-8")
(root / "docs").mkdir(exist_ok=True)
(root / "docs" / "index.html").write_text(html, encoding="utf-8")   # GitHub Pages serves /docs
print("Built web/index.html", len(html), "bytes")
