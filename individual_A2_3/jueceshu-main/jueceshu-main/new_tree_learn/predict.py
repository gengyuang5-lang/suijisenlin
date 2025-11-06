import argparse
from typing import Any, Dict

import pickle
import csv
import openpyxl
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE


def main():
    parser = argparse.ArgumentParser(description="Predict default for new loan applications using a trained model")
    parser.add_argument("--model", required=True, help="Path to trained model .joblib")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--input_csv", help="CSV file with same feature columns as training (no target)")
    group.add_argument("--input_xlsx", help="Excel file with same feature columns as training (no target)")
    group.add_argument("--json", help="Single JSON object string of a sample, e.g. '{\"age\":30,...}'")
    parser.add_argument("--output_csv", default=None, help="Optional path to save predictions (UTF-8 BOM for Excel)")
    parser.add_argument("--output_xlsx", default=None, help="Optional path to save predictions as Excel")
    args = parser.parse_args()

    with open(args.model, 'rb') as f:
        pipeline = pickle.load(f)

    if args.input_csv:
        with open(args.input_csv, 'r', encoding='utf-8', errors='ignore') as f:
            reader = csv.DictReader(f)
            X = list(reader)
    elif args.input_xlsx:
        wb = openpyxl.load_workbook(args.input_xlsx, data_only=True)
        ws = wb.active
        header = [str(c.value).strip() if c.value is not None else "" for c in next(ws.iter_rows(min_row=1, max_row=1))]
        X = []
        for r in ws.iter_rows(min_row=2, values_only=True):
            X.append({header[i]: r[i] for i in range(len(header))})
    else:
        import json
        sample: Dict[str, Any] = json.loads(args.json)
        X = [sample]

    preds = pipeline.predict(X)
    rows = []
    for row, p in zip(X, preds):
        out = dict(row)
        out["prediction"] = p
        rows.append(out)
    if args.output_csv:
        # Use UTF-8 with BOM so legacy Excel opens it correctly
        with open(args.output_csv, 'w', newline='', encoding='utf-8-sig') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [])
            if rows:
                writer.writeheader()
                writer.writerows(rows)
        print(f"Saved predictions to {args.output_csv}")
    if args.output_xlsx:
        wb = openpyxl.Workbook()
        ws = wb.active
        if rows:
            headers = [ILLEGAL_CHARACTERS_RE.sub("", str(h)) for h in list(rows[0].keys())]
            ws.append(headers)
            for r in rows:
                cleaned = []
                for h in headers:
                    val = r.get(h)
                    if isinstance(val, str):
                        val = ILLEGAL_CHARACTERS_RE.sub("", val)
                    cleaned.append(val)
                ws.append(cleaned)
        wb.save(args.output_xlsx)
        print(f"Saved predictions to {args.output_xlsx}")
    else:
        print(rows)


if __name__ == "__main__":
    main()


