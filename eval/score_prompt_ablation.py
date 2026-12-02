import re
import pandas as pd
from pathlib import Path

NUMBER_WORDS = {
    "zero": "0", "one": "1", "two": "2", "three": "3",
    "four": "4", "five": "5", "six": "6", "seven": "7",
    "eight": "8", "nine": "9", "ten": "10",
    "eleven": "11", "twelve": "12", "thirteen": "13",
    "fourteen": "14", "fifteen": "15", "sixteen": "16",
    "seventeen": "17", "eighteen": "18", "nineteen": "19",
    "twenty": "20", "thirty": "30", "forty": "40",
    "fifty": "50", "sixty": "60", "seventy": "70",
    "eighty": "80", "ninety": "90",
}

UNIT_SCALES = {
    "billion": 1_000_000_000, "bn": 1_000_000_000,
    "million": 1_000_000, "mn": 1_000_000,
    "thousand": 1_000, "000s": 1_000,
}


def normalize_number_words(text):
    text = text.lower()
    for word, number in sorted(NUMBER_WORDS.items(),
                               key=lambda item: -len(item[0])):
        text = re.sub(rf"\b{word}\b", number, text)
    return text


def extract_quantities(text):
    if pd.isna(text):
        return []

    text = str(text).lower()
    text = text.replace("\u202f", " ").replace("\xa0", " ")
    text = text.replace(",", "")
    text = text.replace("–", "-").replace("—", "-")
    text = normalize_number_words(text)

    number = r"\d+(?:\.\d+)?"
    unit = r"(?:billion|bn|million|mn|thousand|000s|%|percent)"

    quantities = []
    occupied = []

    range_pattern = re.compile(
        rf"(?<![a-z])({number})\s*({unit})?\s*"
        rf"(?:-|to)\s*({number})\s*({unit})?",
        re.IGNORECASE
    )

    for match in range_pattern.finditer(text):
        first = float(match.group(1))
        second = float(match.group(3))
        shared_unit = (
            (match.group(4) or match.group(2) or "").lower()
        )

        if shared_unit in ("%", "percent"):
            category, scale = "percent", 1
        elif shared_unit in UNIT_SCALES:
            category, scale = "scaled", UNIT_SCALES[shared_unit]
        else:
            category, scale = "plain", 1

        quantities.extend([
            {"value": first * scale, "category": category},
            {"value": second * scale, "category": category},
        ])
        occupied.append(match.span())

    pattern = re.compile(
        rf"(?<![a-z])({number})\s*({unit})?",
        re.IGNORECASE
    )

    for match in pattern.finditer(text):
        if any(start <= match.start() < end for start, end in occupied):
            continue

        value = float(match.group(1))
        unit_value = (match.group(2) or "").lower()

        if unit_value in ("%", "percent"):
            category = "percent"
        elif unit_value in UNIT_SCALES:
            category = "scaled"
            value *= UNIT_SCALES[unit_value]
        else:
            category = "plain"

        quantities.append({"value": value, "category": category})

    return quantities


def improved_numeric_match(expected, actual, tolerance=0.01):
    expected_values = extract_quantities(expected)
    actual_values = extract_quantities(actual)

    if not expected_values or not actual_values:
        return False

    used_actual = set()

    for expected_item in expected_values:
        best_index = None
        best_difference = float("inf")

        for index, actual_item in enumerate(actual_values):
            if index in used_actual:
                continue

            if expected_item["category"] != actual_item["category"]:
                continue

            expected_value = expected_item["value"]
            actual_value = actual_item["value"]

            difference = (
                abs(expected_value - actual_value) /
                max(abs(expected_value), 1e-9)
            )

            if difference <= tolerance and difference < best_difference:
                best_difference = difference
                best_index = index

        if best_index is None:
            return False

        used_actual.add(best_index)

    return True


def run():
    root = Path(__file__).resolve().parents[1]
    source = root / "eval" / "prompt_ablation_scored.csv"
    output = root / "eval" / "prompt_ablation_scored_v2.csv"

    df = pd.read_csv(source)

    df["numeric_match_v2"] = df.apply(
        lambda row: improved_numeric_match(
            row["expected_answer"], row["answer"]
        ),
        axis=1
    )

    df.to_csv(output, index=False)

    print("Evaluations:", len(df))
    print("Improved numeric matches:", int(df["numeric_match_v2"].sum()))
    print("Improved match rate:",
          round(df["numeric_match_v2"].mean() * 100, 2), "%")
    print("Saved:", output)


if __name__ == "__main__":
    run()
