"""Check exposure and commenter definitions on identical newcomer submission cohorts."""
from __future__ import annotations

import json
import logging
import sqlite3
from contextlib import closing

import pandas as pd

from src.config import OUTPUT_DIR, TABLES_DIR
from src.io_utils import fingerprint_paths

log = logging.getLogger(__name__)

# Drive indexed lookups from first-observed accounts, including earlier activity in MIN.
QUERY = """
WITH entrants AS (
    SELECT author, MIN(month) AS entry FROM author_activity
    WHERE subreddit = :sub AND month <= '2025-11'
    GROUP BY author
    HAVING entry BETWEEN '2023-01' AND '2023-11' OR entry BETWEEN '2025-01' AND '2025-11'
), posts AS (
    SELECT s.month, s.submission_id, p.num_comments_observed AS total,
           r.first_reply_latency_minutes AS latency,
           (p.num_comments_observed = r.num_comments_observed AND
            p.author = s.author AND r.author = s.author AND
            r.subreddit = s.subreddit AND p.subreddit = s.subreddit AND
            r.month = s.month AND p.month = s.month AND
            r.created_utc = s.created_utc AND r.created_utc + 604800 < unixepoch('2026-01-01')
            AND (r.first_reply_latency_minutes IS NOT NULL) = (r.num_comments_observed > 0)) AS valid,
           COALESCE(SUM(h.comment_count), 0) AS external,
           SUM(CASE WHEN lower(h.commenter) <> 'automoderator' THEN h.comment_count ELSE 0 END) AS other
    FROM entrants e CROSS JOIN submissions s
    LEFT JOIN post_metrics p USING (submission_id)
    LEFT JOIN response.post_metrics r USING (submission_id)
    LEFT JOIN helper_counts h ON h.submission_id = s.submission_id AND h.is_non_op = 1
    WHERE s.subreddit = :sub AND s.month = e.entry AND s.author = e.author
    GROUP BY s.month, s.submission_id
)
SELECT month, COUNT(*) AS posts, SUM(COALESCE(valid AND total >= external, 0)) AS matched,
       SUM(total > 0) AS any_endpoint,
       SUM(CASE WHEN latency BETWEEN 0 AND 10080 THEN 1 ELSE 0 END) AS any_7d,
       SUM(external > 0) AS external_endpoint, SUM(other > 0) AS other_endpoint,
       SUM(total) AS comments, SUM(external) AS external_comments, SUM(other) AS other_comments
FROM posts GROUP BY month ORDER BY month
"""


def check_community(conn: sqlite3.Connection, grid: pd.DataFrame) -> pd.DataFrame:
    """Reconcile both caches against monthly counts before calculating any rates."""
    sub = grid.subreddit.iat[0]
    data = pd.read_sql_query(QUERY, conn, params={'sub': sub})
    frame = grid.merge(data, how='outer', on='month', validate='one_to_one')
    frame[data.columns[1:]] = frame[data.columns[1:]].fillna(0).astype('int64')
    covered = (frame.newcomer_submissions * frame.newcomer_reply_rate).fillna(0).round()
    if not (frame.posts.eq(frame.matched) & frame.posts.eq(frame.newcomer_submissions)
            & frame.any_endpoint.eq(covered) & frame.any_7d.le(frame.any_endpoint)
            & frame.other_endpoint.le(frame.external_endpoint) & frame.external_endpoint.le(covered)).all():
        raise ValueError(f'Unreconciled cache counts for {sub}')
    keys = ['community_type', 'subreddit', 'month', 'posts', 'comments', 'external_comments', 'other_comments']
    result = frame.melt(id_vars=keys, value_vars=['any_endpoint', 'any_7d', 'external_endpoint', 'other_endpoint'],
                        var_name='definition', value_name='covered')
    result['rate'] = result.covered / result.posts.replace(0, float('nan'))
    return result


def main() -> None:
    """Process one community at a time, retaining aggregate results only."""
    support = pd.read_csv(TABLES_DIR / 'support-capacity-monthly.csv')
    grid = support[support.community_type.isin(['health', 'general']) & support.month.str.match('202[35]-(0.|10|11)')]
    paths = [OUTPUT_DIR / 'cache' / f'{name}.sqlite' for name in ('interactions', 'responsiveness')]
    before = fingerprint_paths(paths)
    if any(wal.exists() and wal.stat().st_size for p in paths for wal in [p.with_suffix('.sqlite-wal')]):
        raise ValueError('Require quiescent SQLite snapshots')
    rows = []
    with closing(sqlite3.connect(f'file:{paths[0]}?mode=ro&immutable=1', uri=True)) as conn:
        conn.execute('ATTACH DATABASE ? AS response', (f'file:{paths[1]}?mode=ro&immutable=1',))
        conn.execute('PRAGMA query_only=ON')
        conn.execute('PRAGMA cache_size=-262144')
        conn.execute('PRAGMA response.cache_size=-131072')
        for record in conn.execute('EXPLAIN QUERY PLAN ' + QUERY, {'sub': 'flu'}):
            log.info('%s', record[-1])
        for sub, frame in grid.groupby('subreddit'):
            rows.append(check_community(conn, frame))
            log.info('%d %s, %d posts', len(rows), sub, frame.newcomer_submissions.sum())
    result = pd.concat(rows, ignore_index=True)
    if len(rows) != 74 or len(result) != 74 * 22 * 4 or fingerprint_paths(paths) != before:
        raise ValueError('Unexpected cohort grid or changed inputs')
    result.to_csv(TABLES_DIR / 'support-dynamics-response-checks.csv', index=False)
    (TABLES_DIR / 'support-dynamics-response-checks.json').write_text(json.dumps({
        'sources': before, 'cohorts': 'Jan-Nov 2023 and 2025, first observed activity month per community',
        'any_7d': 'first recorded latency 0 to 10080 minutes inclusive, negative intervals clamped upstream',
        'any_endpoint': 'any comment through Dec 2025, including self and missing accounts',
        'external_endpoint': 'retained non-posting-author account through Dec 2025',
        'other_endpoint': 'external_endpoint excluding AutoModerator case-insensitively',
        'comments': 'endpoint totals for these posts repeated across definitions, never sum across definitions',
        'checks': 'IDs, authors, community, dates, counts and latency presence agree across caches'
    }, indent=2))


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    main()
