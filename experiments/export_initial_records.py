import csv,json
from pathlib import Path
p=Path('experiments');d=json.loads((p/'rank1_results.json').read_text())
with (p/'initial_tiling_coalescing_records.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['rows','total_columns','start_column','remaining_columns','variant','median_us','batch_1_us','batch_2_us','batch_3_us','batch_4_us','batch_5_us','max_abs_error'])
 for r in d['micro']:w.writerow([r['rows'],128,r['start'],128-r['start'],r['variant'],r['us'],*r['batches_us'],r['max_abs_error']])
