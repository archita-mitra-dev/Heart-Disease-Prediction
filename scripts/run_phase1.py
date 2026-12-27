from src import config as C
from src import data, eda


def main():
    raw = data.load_raw()
    df = data.clean(raw)
    C.CLEAN_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(C.CLEAN_PATH, index=False)
    hospitals, missing = eda.run(df)

    repeats = df.duplicated(subset=[c for c in df.columns if c != "id"]).sum()
    print(f"Rows: {len(df)} | disease: {df[C.TARGET].sum()} | repeated rows (kept): {repeats}")
    print(hospitals.round(3).to_string())
    print(f"\nClean data: {C.CLEAN_PATH}\nReports:    {C.REPORT_DIR}")


if __name__ == "__main__":
    main()
