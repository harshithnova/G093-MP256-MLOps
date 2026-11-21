def clean_training_data(train):
    cleaned = train.copy()
    cleaned["connection"] = (
        cleaned["connection"]
        .str.strip()
        .str.lower()
        .str.replace(" ", "_", regex=False)
        .replace({"sho.": "shop_cum_home", "dom.": "domestic"})
    )
    typo_rows = cleaned["units_kwh"] > 2000
    cleaned.loc[typo_rows, "units_kwh"] //= 10
    stuck_dates = cleaned["date"].between("2026-05-06", "2026-05-28")
    stuck_readings = stuck_dates & cleaned["house_area_sqft"].eq(484)
    cleaned.loc[stuck_readings, "house_area_sqft"] = float("nan")
    return cleaned
if __name__ == "__main__":
    import pandas as pd
    import yaml

    with open("params.yaml", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    raw = pd.read_csv(config["data"]["train"])
    original = raw.copy()
    cleaned = clean_training_data(raw)

    # Check 1: all records are present and the input was preserved.
    counts = cleaned["connection"].value_counts(dropna=False).to_dict()

    # Check 2: only the ten extra-zero targets were corrected.
    target = config["target"]
    typos = original[target] > 2000
    expected_targets = original[target].copy()
    expected_targets.loc[typos] = original.loc[typos, target] // 10

    # Check 3: only the 130 stuck area readings became missing.
    area = "house_area_sqft"
    stuck = original["date"].between("2026-05-06", "2026-05-28") & original[area].eq(484)
    expected_areas = original[area].mask(stuck)

    checks = {
        "Original data preserved": raw.equals(original),
        "All 1,000 records kept in order": (
            len(cleaned) == 1000 and cleaned["record_id"].equals(original["record_id"])
        ),
        "Connection labels correct": (
            counts == {"shop_cum_home": 615, "domestic": 262, "domestic_plus": 123}
        ),
        "Exactly 10 target typos corrected": (
            typos.sum() == 10 and cleaned[target].equals(expected_targets)
        ),
        "Exactly 130 stuck area readings marked missing": (
            stuck.sum() == 130 and cleaned[area].equals(expected_areas)
        ),
    }

    for name, passed in checks.items():
        print(f"{'PASS' if passed else 'FAIL'} - {name}")