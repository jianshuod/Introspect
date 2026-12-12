"""Identity of the teacher and prepared splits stored in a score database."""
import json


def plan_identity(plan):
    identity = {}
    for split in ('train', 'val'):
        state = plan / split / 'state.json'
        if state.exists():
            metadata = json.loads(state.read_bytes())
            files = []
            for shard in metadata['_data_files']:
                stat = (state.parent / shard['filename']).stat()
                files.append((stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns))
            identity[split] = (metadata['_fingerprint'], files)
    if not identity:
        raise ValueError(f'No saved teacher plan splits in {plan}')
    return json.dumps(identity)


def score_identity(db):
    if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='score_identity'").fetchone():
        return db.execute('SELECT plan, model, version FROM score_identity').fetchone()
    return None


def bind_scores(db, identity):
    db.execute('BEGIN IMMEDIATE')
    saved = score_identity(db)
    if saved is None:
        if db.execute('SELECT 1 FROM teacher LIMIT 1').fetchone():
            raise ValueError('Existing scores have no plan or teacher identity. Collect into a new database.')
        db.execute('CREATE TABLE score_identity (plan TEXT, model TEXT, version TEXT)')
        db.execute('INSERT INTO score_identity VALUES (?, ?, ?)', identity)
    elif saved != identity:
        raise ValueError('Score database belongs to a different plan or teacher')
    db.commit()
