"""Write every notebook from the .py file of the same name. Run: python notebooks/build.py"""
import json
import pathlib
import re

here = pathlib.Path(__file__).resolve().parent


def cells(text):
    """[(kind, source)] with kind "markdown", "code" or "run". "run" cells execute the experiment; the rest only define things."""
    out = []
    for block in re.split(r"^# %%", text, flags=re.M)[1:]:
        head, body = block.split("\n", 1)
        kind = head.strip().strip("[]") or "code"
        body = body.strip("\n")
        if kind == "markdown":
            body = "\n".join(re.sub(r"^# ?", "", line) for line in body.split("\n"))
        out.append((kind, body))
    return out


def notebook(text):
    nb = []
    for i, (kind, body) in enumerate(cells(text)):
        cell = {"cell_type": "markdown" if kind == "markdown" else "code", "id": f"c{i:02d}", "metadata": {}, "source": body.splitlines(keepends=True)}
        if kind != "markdown":
            cell.update(execution_count=None, outputs=[])
        nb.append(cell)
    meta = {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "A100"}, "kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"}}
    return {"cells": nb, "metadata": meta, "nbformat": 4, "nbformat_minor": 5}


if __name__ == "__main__":
    for name in ("open_skyjepa", "skyjepa_real"):
        src = (here / f"{name}.py").read_text(encoding="utf-8")
        (here / f"{name}.ipynb").write_text(json.dumps(notebook(src), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
