from pathlib import Path
import csv, hashlib

root = Path(__file__).resolve().parent
with (root / 'SHA256SUMS.csv').open(encoding='utf-8-sig', newline='') as stream:
    files = list(csv.DictReader(stream))
for row in files:
    path = (root / row['file']).resolve()
    if not path.is_relative_to(root) or path.stat().st_size != int(row['bytes']):
        raise ValueError(row['file'])
    with path.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != row['sha256']:
            raise ValueError(row['file'])
print('Verified', len(files), 'files')
