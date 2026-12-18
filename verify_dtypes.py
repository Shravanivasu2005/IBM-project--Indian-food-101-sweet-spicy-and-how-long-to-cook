import csv

with open('Dataset.csv', newline='', encoding='utf-8') as f:
    rows = list(csv.DictReader(f))

TARGET_COLS = ['prep_time', 'cook_time', 'flavor_profile', 'state', 'region']

print('=== Rows with blanked-out previously-sentinel fields ===')
for r in rows:
    missing = [c for c in TARGET_COLS if r[c] == '']
    if missing:
        print(f"{r['name'][:30]:<30} missing: {missing}")

remaining = [(r['name'], c) for r in rows for c in TARGET_COLS if r[c] == '-1']
print(f"\nRemaining -1 sentinels: {len(remaining)}  (should be 0)")

bad_num = [(r['name'], c, r[c]) for r in rows for c in ['prep_time', 'cook_time'] if r[c] and not r[c].isdigit()]
print(f"Non-numeric in prep_time/cook_time: {len(bad_num)}  (should be 0)")

print(f"\nTotal rows: {len(rows)}")
