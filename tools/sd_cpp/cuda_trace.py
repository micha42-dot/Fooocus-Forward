"""Summarize kernel and copy activity from an optional Nsight Systems SQLite export."""
import argparse
from pathlib import Path
import sqlite3


def summarize(db):
    tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if not {'CUPTI_ACTIVITY_KIND_KERNEL', 'StringIds'} <= tables:
        raise ValueError('No CUDA kernel table. Export a capture with CUDA tracing enabled.')
    rows = db.execute("""
        SELECT s.value, count(*), sum(k.end - k.start)
        FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.demangledName
        WHERE k.end >= k.start
        GROUP BY s.value ORDER BY sum(k.end - k.start) DESC
    """).fetchall()
    total = sum(row[2] for row in rows)
    if not total:
        raise ValueError('No timed CUDA kernels in this trace.')
    print('Summed kernel durations (overlap included):', round(total / 1e6, 2), 'ms')
    for name, calls, ns in rows[:12]:
        print(f'{100 * ns / total:5.1f}%  {ns/1e6:9.2f} ms  {calls:6d} calls  {name[:150]}')
    if 'CUPTI_ACTIVITY_KIND_MEMCPY' in tables:
        for kind, count, size, ns in db.execute("""
            SELECT copyKind, count(*), sum(bytes), sum(end-start)
            FROM CUPTI_ACTIVITY_KIND_MEMCPY GROUP BY copyKind ORDER BY sum(bytes) DESC
        """):
            label = {1: 'Host -> GPU', 2: 'GPU -> host', 8: 'GPU -> GPU'}.get(kind, f'Kind {kind}')
            print(f'{label}: {count} copies, {size/1048576:.1f} MiB, {ns/1e6:.2f} ms')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace', type=Path)
    args = parser.parse_args()
    connection = sqlite3.connect(args.trace.resolve(strict=True).as_uri() + '?mode=ro', uri=True)
    try:
        summarize(connection)
    finally:
        connection.close()
