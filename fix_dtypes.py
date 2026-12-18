"""
fix_dtypes.py
Fix data-type issues in Dataset.csv:
  - prep_time, cook_time : already integers; replace sentinel -1 with NaN
  - flavor_profile       : string column using -1 as a "missing" code  → empty string
  - state, region        : string columns using -1 as a "missing" code → empty string
Writes the corrected file back in-place (original backed up as Dataset.csv.bak).
"""

import csv
import shutil
import os

SRC  = "Dataset.csv"
BAK  = "Dataset.csv.bak"
TMP  = "Dataset_fixed_tmp.csv"

# Columns that are numeric — sentinel -1 → blank (empty = NA in most tools)
NUMERIC_COLS = {"prep_time", "cook_time"}

# Columns that are text/categorical — -1 is a bogus numeric code → blank
TEXT_SENTINEL_COLS = {"flavor_profile", "state", "region"}

shutil.copy2(SRC, BAK)
print(f"Backup saved to {BAK}")

changes = 0

with open(SRC, newline="", encoding="utf-8") as fin, \
     open(TMP, "w", newline="", encoding="utf-8") as fout:

    reader = csv.DictReader(fin)
    fieldnames = reader.fieldnames

    writer = csv.DictWriter(fout, fieldnames=fieldnames)
    writer.writeheader()

    for row in reader:
        # Fix numeric columns: ensure they are ints or blank
        for col in NUMERIC_COLS:
            val = row[col].strip()
            if val == "-1":
                row[col] = ""          # missing → blank
                changes += 1
            # else keep the integer string as-is (already a number)

        # Fix text columns: replace -1 sentinel with blank
        for col in TEXT_SENTINEL_COLS:
            val = row[col].strip()
            if val == "-1":
                row[col] = ""
                changes += 1

        writer.writerow(row)

os.replace(TMP, SRC)
print(f"Done. {changes} sentinel -1 values replaced with blank (empty).")
print(f"Original backed up at {BAK}")
