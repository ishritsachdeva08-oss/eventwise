"""Convert eventwise_pipeline.py ('# %%' cells) into EventWise.ipynb (no extra packages needed)."""
import json, re
from pathlib import Path
root = Path(__file__).resolve().parent.parent
chunks = re.split(r"^# %%", (root / "eventwise_pipeline.py").read_text(encoding="utf-8"), flags=re.M)[1:]
cells = []
for ch in chunks:
    head, _, body = ch.partition("\n")
    body = body.strip("\n")
    if "[markdown]" in head:
        text = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in body.splitlines())
        cells.append({"cell_type": "markdown", "metadata": {}, "source": text.splitlines(True)})
    else:
        cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": body.splitlines(True)})
nb = {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}}}
(root / "EventWise.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("Built EventWise.ipynb with", len(cells), "cells")
