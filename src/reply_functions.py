"""Reconstruct thread order on four indexed months, exporting aggregate cells only."""
from __future__ import annotations

import csv
import hashlib
import json
import logging
import pickle
import resource
import sqlite3
import time
from collections import Counter, defaultdict
from contextlib import closing
from itertools import groupby
from pathlib import Path
from typing import Iterator, NamedTuple

import orjson
import pandas as pd
import zstandard as zstd

from src.config import OUTPUT_DIR, TABLES_DIR, ZSTD_MAX_WINDOW_SIZE
from src.interactions import _valid_author
from src.io_utils import extract_created_utc, fingerprint_hash, fingerprint_paths
from src.support_dynamics import _merge_histories

log = logging.getLogger(__name__)
CACHE = OUTPUT_DIR / 'cache'
OUT = TABLES_DIR / 'round2'
MONTHS = pd.date_range('2022-02', '2025-12', freq='MS').strftime('%Y-%m').tolist()
WIDTH = len(MONTHS)
WINDOWS = ('2023-05', '2023-08', '2025-05', '2025-08')
DAY = 86400
WEEK = 7 * DAY
ROLES = ('continuing', 'reactivated', 'newcomer', 'converting')
RULES = ('main', 'respondent12', 'both12')
Comment = tuple[int, str, str, bool]


class Post(NamedTuple):
    """Submission and independent endpoint checks."""

    op: str
    posted: int
    total: int
    latency: int
    other: int
    external: int


class HistoryReader(pickle.Unpickler):
    """Limit existing pilot checkpoints to plain builtins."""

    def find_class(self, module: str, name: str) -> object:
        """Reject object constructors."""
        raise pickle.UnpicklingError('Unexpected constructor in checkpoint')


def frame_lines(path: Path, offset: int, size: int) -> Iterator[bytes]:
    """Decode just one indexed frame as in the November pilot."""
    decoder = zstd.ZstdDecompressor(max_window_size=ZSTD_MAX_WINDOW_SIZE).decompressobj()
    with path.open('rb') as data:
        data.seek(offset)
        tail = b''
        while size:
            block = data.read(min(size, 1 << 20))
            if not block:
                raise EOFError('Short compressed frame')
            size -= len(block)
            lines = (tail + decoder.decompress(block)).split(b'\n')
            tail = lines.pop()
            yield from lines
        if not decoder.eof or decoder.unused_data or tail:
            raise ValueError('Frame boundary mismatch')


def history(state: int, t: int, span: int = WIDTH) -> str:
    """Classify a current eligible event using only months strictly before t."""
    prior = (1 << t) - (1 << max(t - span, 0))
    responding = (state >> WIDTH) & prior
    if responding:
        return 'continuing' if responding & (1 << (t - 1)) else 'reactivated'
    return 'converting' if state & prior else 'newcomer'


def cohort(state: int, t: int, span: int = WIDTH) -> str:
    """Retain the first observed activity month, or test a fixed observation span."""
    return 'prior' if state & ((1 << t) - (1 << max(t - span, 0))) else 'new'


def eligible(post: Post, events: list[Comment], end: int, counts: Counter) -> list[Comment]:
    """Reconcile clamped cache latency, then exclude pre-post events before ordering."""
    op, posted, total, latency, other, external = post
    if posted + WEEK >= end:
        raise ValueError('Censored thread')
    assert len({e[1] for e in events}) == len(events) <= total
    counts['posts'] += 1
    counts['any_endpoint'] += total > 0
    kept = []
    any_week = auto = False
    first = WEEK + 1
    for stamp, key, who, direct in events:
        age = stamp - posted
        first = min(first, max(0, age))
        if age < 0:
            counts['negative'] += 1
        elif age > WEEK:
            counts['after_week_in_frame'] += 1
        else:
            any_week = True
            if not who:
                counts['missing'] += 1
            elif who == op:
                counts['self'] += 1
            elif who.casefold() == 'automoderator':
                auto = True
                counts['auto'] += 1
            elif not op:
                counts['unknown_op_comments'] += 1
            else:
                kept.append((stamp, key, who, direct))
    assert min(latency, WEEK + 1) == first
    counts['any_7d'] += any_week
    counts['clamped_7d'] += first <= WEEK
    counts['linked'] += len(events)
    if op:
        assert bool(kept) <= other <= external <= bool(total) and (auto or bool(kept)) <= external
        counts['other_endpoint'] += other
        counts['external_endpoint'] += external
        counts['external_7d'] += auto or bool(kept)
        counts['covered'] += bool(kept)
        counts['comments'] += len(kept)
        if kept:
            kept.sort()
            counts['direct_first'] += kept[0][3]
            counts['ties'] += len(kept) > 1 and kept[0][0] == kept[1][0]
    return kept


def ratio(a: float, b: float) -> float | None:
    """An empty denominator has no rate."""
    return a / b if b else None


def role_rows(accounts: dict, posts: int) -> Iterator[dict]:
    """Aggregate within a single poster cohort, counting each contributing account once."""
    sums = {}
    for role in ROLES:
        values = accounts.get(role, {}).values()
        c = sum(v[0] for v in values)
        f = sum(v[1] for v in values)
        a = len(values)
        sums[role] = dict(accounts=a, comments=c, first=f, later=c-f,
                          starters=sum(v[1] > 0 for v in values),
                          account_sum=sum(v[1]/v[0] for v in values),
                          single=sum(v[0] == 1 for v in values), five_plus=sum(v[0] >= 5 for v in values),
                          first_per_comment=ratio(f, c), first_per_account=ratio(f, a),
                          first_per_post=ratio(f, posts), comments_per_account=ratio(c, a))
    for role, row in sums.items():
        shares = {k + '_share': ratio(row[k], sum(v[k] for v in sums.values()))
                  for k in ('accounts', 'comments', 'first', 'later')}
        gap = None
        if shares['first_share'] is not None and shares['later_share'] is not None:
            gap = 100 * (shares['first_share'] - shares['later_share'])
        yield dict(role=role, posts=posts, **row, **shares, gap_pp=gap)


def timing_rows(events: list, states: dict[str, int], t: int) -> Iterator[dict]:
    """Summarize prior sampled activity without using other events in the same second."""
    previous: dict[str, tuple[int, int, int]] = {}
    bins: dict[tuple, Counter] = defaultdict(Counter)
    for stamp, simultaneous in groupby(sorted(events), key=lambda x: x[0]):
        updates: dict[str, tuple[int, int, int]] = {}
        day = stamp // DAY
        for _, who, age, group, role, first, direct in simultaneous:
            n, days, last = previous.get(who, (0, 0, 0))
            updates[who] = (updates.get(who, (n,))[0]+1, days | (1 << (day % 32)), stamp)
            age_bin = 0 if age < 600 else 1 if age < 3600 else 2 if age < 21600 else 3 if age < DAY else 4
            intensity = 0 if not n else 1 if n < 5 else 2
            row = bins[group, role, age_bin, intensity, first]
            row['comments'] += 1
            row['direct'] += direct
            row['age_seconds'] += age
            row['prior_days'] += days.bit_count()
            row['prior_events'] += n
            row['previous_seconds'] += stamp-last if last else 0
            past = states[who] & ((1 << t)-1)
            row['prior_month_known'] += bool(past)
            row['months_since'] += t+1-past.bit_length() if past else 0
            row['response_months12'] += ((states[who] >> (WIDTH+t-12)) & 4095).bit_count()
            row[f'utc{stamp % DAY // 21600}'] += 1
            row[f'day{(day+3) % 7}'] += 1
        previous.update(updates)
    for (group, role, age_bin, intensity, first), row in sorted(bins.items()):
        yield dict(cohort=group, role=role, age_bin=age_bin, intensity=intensity, first=first, **row)


def summarize(posts: dict[str, Post], linked: dict, states: dict[str, int], t: int,
              start: int, expected: int) -> tuple[list, list, list]:
    """Reconcile full-month newcomer counts and classify sampled threads and comments."""
    totals: dict[tuple, Counter] = defaultdict(Counter)
    users: dict[tuple, dict] = defaultdict(lambda: defaultdict(dict))
    timeline = []
    entrants = 0
    for key, post in posts.items():
        op = post.op
        state = states[op] if op else 0
        if op:
            assert state & (1 << t)
            entrants += cohort(state, t) == 'new'
        if post.posted >= start + 23*DAY:
            continue
        main = cohort(state, t) if op else 'unknown'
        recent = cohort(state, t, 12) if op else 'unknown'
        counts: Counter = Counter()
        replies = eligible(post, linked.get(key, []), start+31*DAY, counts)
        totals['main', main].update(counts)
        totals['both12', recent].update(counts)
        for i, (stamp, _, who, direct) in enumerate(replies):
            flags = states[who]
            assert flags & (1 << t) and flags & (1 << (WIDTH+t))
            full, short = history(flags, t), history(flags, t, 12)
            timeline.append((stamp, who, stamp-post.posted, main, full, int(i == 0), direct))
            for rule, group, role in [('main', main, full), ('respondent12', main, short), ('both12', recent, short)]:
                acc = users[rule, group][role].setdefault(who, [0, 0])
                acc[0] += 1
                acc[1] += i == 0
    assert entrants == expected, (entrants, expected)
    reception: list[dict] = []
    roles: list[dict] = []
    for rule in RULES:
        for group in ('new', 'prior', 'unknown'):
            counts = totals['both12' if rule == 'both12' else 'main', group]
            if rule != 'respondent12':
                reception.append(dict(rule=rule, cohort=group, **counts))
            if group != 'unknown':
                rows = list(role_rows(users[rule, group], counts['posts']))
                assert sum(r['first'] for r in rows) == counts['covered']
                assert sum(r['comments'] for r in rows) == counts['comments']
                roles.extend(dict(rule=rule, cohort=group, **row) for row in rows)
    return reception, roles, list(timing_rows(timeline, states, t))


QUERY = """
SELECT s.submission_id,s.author,s.created_utc,p.num_comments_observed,p.first_reply_latency_minutes,
       EXISTS(SELECT 1 FROM helper_counts h WHERE h.submission_id=s.submission_id AND h.is_non_op=1
              AND lower(h.commenter)<>'automoderator'),
       EXISTS(SELECT 1 FROM helper_counts h WHERE h.submission_id=s.submission_id AND h.is_non_op=1)
FROM submissions s LEFT JOIN r.post_metrics p USING (submission_id)
WHERE s.subreddit=? AND s.month=?
"""


def budget() -> int:
    """Stop between bounded blocks if the local resource envelope is exceeded."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if peak > 16 * 1024**2 or time.monotonic() - START > 7200:
        raise RuntimeError('Round 2 processing budget exceeded')
    return peak


def extract(month: str, grid: pd.DataFrame, source: Path, frame: dict, chunks: list[Path]) -> list[list]:
    """Process one calendar frame and release all identifiers before the next."""
    start = int(pd.Timestamp(month, tz='UTC').timestamp())
    t = MONTHS.index(month)
    posts: dict[str, dict[str, Post]] = {}
    names: dict[str, set[str]] = defaultdict(set)
    lookup = {}
    with closing(sqlite3.connect(f'file:{CACHE}/interactions.sqlite?mode=ro&immutable=1', uri=True)) as db:
        db.execute('ATTACH DATABASE ? AS r', (f'file:{CACHE}/responsiveness.sqlite?mode=ro&immutable=1',))
        db.execute('PRAGMA query_only=ON')
        db.execute('PRAGMA cache_size=-262144')
        db.execute('PRAGMA r.cache_size=-131072')
        for sub, row in grid.iterrows():
            posts[sub] = {}
            for key, op, posted, total, latency, other, external in db.execute(QUERY, (sub, month)):
                assert start <= posted < start + 31*DAY and total is not None
                assert (total > 0) == (latency is not None)
                who = _valid_author(op) or ''
                posts[sub][key] = Post(who, posted, total, round(latency*60) if total else WEEK+1, other, external)
                if posted < start+23*DAY:
                    lookup[key] = sub
                if who:
                    names[sub].add(who)
            assert len(posts[sub]) == row.submissions
            budget()
    log.info('%s %d sampled posts, peak %d KiB', month, len(lookup), budget())
    linked: dict[str, list[Comment]] = defaultdict(list)
    count = 0
    for line in frame_lines(source, int(frame['offset']), int(frame['compressed_bytes'])):
        count += 1
        if count % 500000 == 0:
            budget()
        record = orjson.loads(line)
        link = record.get('link_id', '')
        if not link.startswith('t3_') or (sub := lookup.get(link[3:])) is None:
            continue
        stamp = extract_created_utc(record)
        assert stamp is not None and start <= stamp < start+31*DAY and record.get('id')
        who = _valid_author(record.get('author') or '') or ''
        linked[link[3:]].append((stamp, record['id'], who, record.get('parent_id') == link))
        if who:
            names[sub].add(who)
    assert count == int(frame['newlines'])
    del lookup
    log.info('%s %d records decoded, peak %d KiB', month, count, budget())
    states: dict[str, dict[str, int]] = {}
    for path in chunks:
        with path.open('rb') as stream:
            saved = HistoryReader(stream).load()
        subset = {s: {k: saved[s][k] for k in keys if k in saved[s]} for s, keys in names.items()}
        del saved
        _merge_histories(states, subset, WIDTH)
        del subset
        log.info('%s %s, peak %d KiB', month, path.name, budget())
    del names
    outputs: list[list] = [[], [], []]
    for sub, row in grid.iterrows():
        for dest, rows in zip(outputs, summarize(posts.pop(sub), linked, states.pop(sub, {}), t, start,
                                                row.newcomer_submissions), strict=True):
            dest.extend(dict(community_type=row.community_type, subreddit=sub, month=month, **r) for r in rows)
        budget()
    return outputs


def main() -> None:
    """Validate source provenance and checkpoint complete aggregate frames only."""
    meta = json.loads((TABLES_DIR / 'support-dynamics-metadata.json').read_text())
    cache = CACHE / 'support-dynamics' / ('v1-' + fingerprint_hash(meta['partition_sources']))
    chunks = [cache / f'histories-{i}.pickle' for i in range(3)]
    source = Path('data/processed') / next(iter(meta['audit_sources']['comment_files']))
    index = OUTPUT_DIR / 'audit/2026-10-27/repaired-comments-frame-counts.csv'
    with index.open() as stream:
        frames = {r['month']: r for r in csv.DictReader(stream)}
    assert list(frames) == MONTHS and sum(int(r['compressed_bytes']) for r in frames.values()) == source.stat().st_size
    paths = [CACHE / f'{name}.sqlite' for name in ('interactions', 'responsiveness')]
    assert fingerprint_paths(paths) == json.loads((TABLES_DIR/'support-dynamics-response-checks.json').read_text())['sources']
    assert fingerprint_paths([source]) == meta['audit_sources']['comment_files']
    assert not any(p.exists() and p.stat().st_size for p in (db.with_suffix('.sqlite-wal') for db in paths))
    files = [TABLES_DIR / name for name in ('support-capacity-monthly.csv', 'community-monthly-panel.csv')]
    inputs = [*paths, source, index, *chunks, *files, Path(__file__)]
    before = fingerprint_paths(inputs)
    grid = pd.read_csv(files[0]).merge(pd.read_csv(files[1])[['subreddit','month','submissions']],
                                      on=['subreddit','month'], validate='one_to_one')
    grid = grid[grid.community_type.isin(['health','general'])].set_index('subreddit').sort_index()
    OUT.mkdir(exist_ok=True)
    names = ['thread-reception', 'role-functions', 'role-timing']
    manifest = dict(inputs=before, frames={m: frames[m] for m in WINDOWS},
                    code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    for month in WINDOWS:
        marker = OUT / f'{month}.json'
        if marker.exists() and json.loads(marker.read_text()) == manifest:
            continue
        sample = grid[grid.month.eq(month)]
        assert sample.community_type.value_counts().to_dict() == {'health':62, 'general':12}
        log.info('Starting %s', month)
        results = extract(month, sample, source, frames[month], chunks)
        assert before == fingerprint_paths(inputs)
        for name, rows in zip(names, results, strict=True):
            pd.DataFrame(rows).to_csv(OUT/f'{month}-{name}.csv', index=False)
        marker.write_text(json.dumps(manifest, indent=2))
        log.info('%s complete, elapsed %.1fs, peak %d KiB', month, time.monotonic()-START, budget())
    for name in names:
        data = pd.concat([pd.read_csv(OUT/f'{month}-{name}.csv') for month in WINDOWS], ignore_index=True)
        if name != 'role-functions':
            data = data.fillna(0)
            if name == 'thread-reception':
                cols = ['other_endpoint','external_endpoint','covered','external_7d','comments','direct_first','ties']
                data.loc[data.cohort.eq('unknown'), cols] = float('nan')
        data.to_csv(OUT/f'round2-{name}.csv', index=False)
    (OUT/'round2-analysis-metadata.json').write_text(json.dumps(manifest, indent=2))


START = time.monotonic()
if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    main()
