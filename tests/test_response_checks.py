"""Small two-cache check with empty, ineligible and boundary cases."""
import sqlite3

import pandas as pd
import pytest

from src.response_checks import check_community


def test_matched_response_definitions() -> None:
    """Self, unknown, automated, eligible and late comments have different meanings."""
    conn = sqlite3.connect(':memory:')
    conn.executescript("""
        ATTACH DATABASE ':memory:' AS response;
        CREATE TABLE author_activity (subreddit, month, author);
        INSERT INTO author_activity VALUES ('s','2023-01','new'),('s','2022-10','old'),('s','2023-01','old');
        CREATE TABLE submissions (submission_id,subreddit,month,author,created_utc);
        CREATE TABLE post_metrics (submission_id,subreddit,month,author,num_comments_observed);
        CREATE TABLE response.post_metrics (submission_id,subreddit,month,author,created_utc,
                                            num_comments_observed,first_reply_latency_minutes);
        CREATE TABLE helper_counts (submission_id,commenter,is_non_op,comment_count);
        INSERT INTO helper_counts VALUES (1,'new',0,1),(2,'AutoModerator',1,1),(3,'a',1,1),
                                         (3,'b',1,1),(4,'a',1,1);
    """)
    for number, (total, latency) in enumerate([(1, 0), (1, 1), (2, 10080), (1, 10081),
                                               (0, None), (1, 4), (0, None)], 1):
        post = (number, 's', '2023-01', 'old' if number == 7 else 'new')
        conn.execute('INSERT INTO submissions VALUES (?,?,?,?,1672531200)', post)
        conn.execute('INSERT INTO post_metrics VALUES (?,?,?,?,?)', (*post, total))
        conn.execute('INSERT INTO response.post_metrics VALUES (?,?,?,?,1672531200,?,?)', (*post, total, latency))
    grid = pd.DataFrame(dict(community_type='health', subreddit='s', month=['2023-01', '2023-02'],
                             newcomer_submissions=[6, 0], newcomer_reply_rate=[5/6, float('nan')]))
    rows = check_community(conn, grid)
    assert rows[rows.posts.eq(0)].rate.isna().all()
    assert rows[rows.posts.eq(6)].set_index('definition').covered.to_dict() == {
        'any_endpoint': 5, 'any_7d': 4, 'external_endpoint': 3, 'other_endpoint': 2}
    assert rows[rows.posts.eq(6)].other_comments.eq(3).all()
    conn.execute('DELETE FROM response.post_metrics WHERE submission_id=5')
    with pytest.raises(ValueError, match='Unreconciled'):
        check_community(conn, grid)
    conn.close()
