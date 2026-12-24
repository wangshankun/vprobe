import re
import shutil
from pathlib import Path


def parse_answer(answer):
    match = re.match(r'^[\s*"\x27]*(yes|no)\b', answer, flags=re.I)
    return match[1].lower() if match else "invalid"


def record(row, answer, out):
    image = Path(row["image"])
    relative = Path("samples") / image.name
    if not (out / relative).exists():
        shutil.copyfile(image, out / relative)
    prediction = parse_answer(answer)
    return {
        **row,
        "image": str(relative),
        "answer": answer,
        "prediction": prediction,
        "correct": prediction == row["label"],
    }


def metrics(rows):
    tp = sum(x["label"] == "yes" and x["prediction"] == "yes" for x in rows)
    fp = sum(x["label"] == "no" and x["prediction"] == "yes" for x in rows)
    positive = sum(x["label"] == "yes" for x in rows)
    negative = len(rows) - positive

    def ratio(a, b):
        return a / b if b else 0.0

    return dict(
        accuracy=ratio(sum(x["correct"] for x in rows), len(rows)),
        precision=ratio(tp, tp + fp),
        recall=ratio(tp, positive),
        f1=ratio(2 * tp, tp + fp + positive),
        hallucination_rate=ratio(fp, negative),
        invalid=sum(x["prediction"] == "invalid" for x in rows),
    )


def summarize(rows):
    return dict(
        quality=metrics(rows),
        subsets={
            key: metrics([r for r in rows if r["subset"] == key])
            for key in sorted({r["subset"] for r in rows})
        },
    )
