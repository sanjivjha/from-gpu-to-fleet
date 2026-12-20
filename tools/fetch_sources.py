"""Download the third-party files that some checks read: three MLPerf Inference result summaries
(MLCommons, from its public results repositories on GitHub) and the text of the EAGLE-3 paper
(arXiv 2503.01840). They are not stored here; run this once before tools/recompute.py.

    python3 tools/fetch_sources.py

Needs internet access and, for the paper, `pdftotext` (poppler-utils).
"""
import os, subprocess, urllib.request

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
MLP = os.path.join(ROOT, "sources", "fulltext", "mlperf")
FILES = [
    ("https://raw.githubusercontent.com/mlcommons/inference_results_v5.1/main/summary_results.json", os.path.join(MLP, "summary_v5.1.json")),
    ("https://raw.githubusercontent.com/mlcommons/inference_results_v6.0/main/summary_results.json", os.path.join(MLP, "summary_v6.0.json")),
    ("https://raw.githubusercontent.com/mlcommons/inference_results_v6.1/main/summary.json", os.path.join(MLP, "mlperf_inference_v6.1_summary_results.json")),
]

def main():
    os.makedirs(MLP, exist_ok=True)
    for url, path in FILES:
        if not os.path.exists(path):
            urllib.request.urlretrieve(url, path)
        print("ok", os.path.relpath(path, ROOT))
    txt = os.path.join(ROOT, "sources", "fulltext", "2503.01840.txt")
    if not os.path.exists(txt):
        pdf = txt[:-4] + ".pdf"
        urllib.request.urlretrieve("https://arxiv.org/pdf/2503.01840", pdf)
        subprocess.run(["pdftotext", "-layout", pdf, txt], check=True)
        os.remove(pdf)
    print("ok", os.path.relpath(txt, ROOT))

if __name__ == "__main__":
    main()
