"""Refresh the short README results table from saved evaluation reports."""

import json
from pathlib import Path


def replace_section(text: str, name: str, body: str) -> str:
    start, end = f"<!-- {name} START -->", f"<!-- {name} END -->"
    before, rest = text.split(start)
    _, after = rest.split(end)
    return before + start + "\n" + body + "\n" + end + after


if __name__ == "__main__":
    training = json.loads(Path("reports/training.json").read_text())
    evaluation = json.loads(Path("reports/evaluation.json").read_text())
    names = {"logistic": "Logistic Regression", "xgboost": "XGBoost"}
    lines = [
        "| Model | Average Precision | ROC-AUC | Precision | Recall | Reviewed | Declined |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, result in evaluation.items():
        total = sum(result["decisions"].values())
        lines.append(
            f"| {names.get(name, name)} | {result['average_precision']:.4f} | "
            f"{result['roc_auc']:.4f} | {result['precision']:.4f} | {result['recall']:.4f} | "
            f"{result['decisions']['REVIEW'] / total:.1%} | {result['decisions']['DECLINE']} |"
        )
    selected = training["selected_model"]
    result = evaluation[selected]
    policy = result["policy"]
    declined = result["decisions"]["DECLINE"]
    lines += [
        "",
        f"**{names.get(selected, selected)}** was selected because it had the lowest "
        "estimated cost on the validation data.",
        "",
        f"Its review threshold is **{policy['review_threshold']:.3f}**, chosen as the cheapest "
        "threshold that keeps the review queue within capacity on validation data. Its decline "
        f"threshold is **{policy['decline_threshold']:.3f}**, the calibrated probability above "
        "which declining costs less than reviewing. "
        f"It declined {declined} test transactions, "
        f"of which {result['declined_fraud']} were fraud.",
    ]
    path = Path("README.md")
    text = replace_section(path.read_text(encoding="utf-8"), "RESULTS", "\n".join(lines))
    path.write_text(text, encoding="utf-8")
