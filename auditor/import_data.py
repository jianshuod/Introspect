from pathlib import Path
import zipfile,json,io,shutil
root=Path(__file__).resolve().parent
p=root/'data/source/qwen38-27b-audit-analysis-20261124.zip'
with zipfile.ZipFile(p) as z:
 index=json.loads(z.read('index.json'))
 for e in index['entries']:
  dest=root/'data/traces'/e['trace_id'];dest.mkdir(parents=True,exist_ok=True)
  with zipfile.ZipFile(io.BytesIO(z.read('traces/'+e['file']))) as t:
   for n in t.namelist():
    if Path(n).name!=n:raise ValueError('Unsafe archive member')
    (dest/n).write_bytes(t.read(n))
 (root/'data/index.json').write_text(json.dumps(index,ensure_ascii=False))
target=root/'data/tokenizer';target.mkdir(exist_ok=True)
for f in ['tokenizer.json','tokenizer_config.json']:
 shutil.copy2('/mnt/kpfs_qyang/djs/models/Qwen3.8-27B-FP8/'+f,target/f)
print('Imported',len(index['entries']),'traces')
