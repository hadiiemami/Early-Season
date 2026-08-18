# audit_plots_vs_csv.py
from __future__ import annotations
import os, re, json
from pathlib import Path

PROJECT_ROOT = Path(".").resolve()

# Patterns (simple but effective)
SAVEFIG = re.compile(r"savefig\(\s*[ru]?['\"]([^'\"]+)['\"]")
GGSAVE  = re.compile(r"ggsave\(\s*['\"]([^'\"]+)['\"]")
TOCSV   = re.compile(r"to_csv\(\s*[ru]?['\"]([^'\"]+)['\"]")
WRITECSV= re.compile(r"write\.csv\(\s*[^,]+,\s*['\"]([^'\"]+)['\"]")

TEXT_EXT = {".py", ".R", ".ipynb"}

def scan_text_files(root: Path):
    plot_files = []   # list of (path, outname)
    csv_files  = []   # list of (path, outname)
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        if p.suffix not in TEXT_EXT:
            continue
        try:
            txt = p.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue

        for m in SAVEFIG.finditer(txt):
            plot_files.append((p, m.group(1)))
        for m in GGSAVE.finditer(txt):
            plot_files.append((p, m.group(1)))

        for m in TOCSV.finditer(txt):
            csv_files.append((p, m.group(1)))
        for m in WRITECSV.finditer(txt):
            csv_files.append((p, m.group(1)))

    return plot_files, csv_files

def norm_base(name: str) -> str:
    # compare by basename without extension
    base = os.path.basename(name)
    base = re.sub(r"\.(png|jpg|jpeg|tiff|tif|pdf|svg)$", "", base, flags=re.I)
    base = re.sub(r"\.(csv)$", "", base, flags=re.I)
    return base.lower()

def main():
    plots, csvs = scan_text_files(PROJECT_ROOT)

    # Build index for CSV by base name
    csv_index = {}
    for src, out in csvs:
        b = norm_base(out)
        csv_index.setdefault(b, []).append({"csv": out, "defined_in": str(src.relative_to(PROJECT_ROOT))})

    # Match plots -> CSV by same base name
    results = []
    for src, out in plots:
        b = norm_base(out)
        matches = csv_index.get(b, [])
        results.append({
            "plot": out,
            "plot_defined_in": str(src.relative_to(PROJECT_ROOT)),
            "csv_matches": matches,
            "has_csv": bool(matches),
        })

    # Sort: missing CSV first
    results.sort(key=lambda x: (x["has_csv"], x["plot"].lower()))

    # Print summary
    print(f"Found plots: {len(results)} | Found csv writes: {len(csvs)}")
    missing = [r for r in results if not r["has_csv"]]
    print(f"Plots WITHOUT matching CSV: {len(missing)}")

    # Save full report
    out_path = PROJECT_ROOT / "plot_csv_audit_report.json"
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Report saved: {out_path}")

    # Also print a readable list
    for r in results:
        print("-" * 80)
        print(f"PLOT: {r['plot']}  (in: {r['plot_defined_in']})")
        if r["csv_matches"]:
            for m in r["csv_matches"]:
                print(f"  CSV: {m['csv']}  (in: {m['defined_in']})")
        else:
            print("  CSV: ❌ Not found (by same-base-name matching)")

if __name__ == "__main__":
    main()
