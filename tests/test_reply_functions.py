"""Small thread histories with null and reversed share contrasts."""
from collections import Counter

import pytest

from src.reply_functions import DAY, WEEK, WIDTH, Post, eligible, history, ratio, role_rows, summarize


def test_order_and_exclusions() -> None:
    """Retain a nested first and the exact boundary, accounting for all exclusions."""
    counts: Counter = Counter()
    events = [(-1, '1', 'early', True), (0,'2','',True), (1,'3','op',True),
              (2,'4','AutoModerator',True), (3,'b','b',True), (3,'a','a',False),
              (WEEK,'5','b',False), (WEEK+1,'6','c',True)]
    result = eligible(Post('op',0,8,0,1,1),events,WEEK+1,counts)
    assert [r[1] for r in result] == ['a','b','5']
    assert counts['negative'] == counts['ties'] == counts['self'] == counts['auto'] == counts['missing'] == 1
    assert counts['direct_first'] == 0
    for op,who in [('op','op'),('op','automoderator'),('','a'),('op','')]:
        assert not eligible(Post(op,0,1,0,0,1),[(0,'1',who,True)],WEEK+1,Counter())
    with pytest.raises(ValueError):
        eligible(Post('op',0,0,WEEK+1,0,0),[],WEEK,Counter())
    counts = Counter()
    eligible(Post('op',0,1,0,1,1),events[:1],WEEK+1,counts)
    assert counts['clamped_7d'] == 1 and not counts['any_7d']


def test_prior_month_and_repeated_accounts() -> None:
    """Use only the past for history and equal-second intensity."""
    t = 14
    def active(i):
        """Set both participation flags."""
        return (1 << i) | (1 << (i+WIDTH))
    state = active(t) | active(t-12) | active(t+1)
    assert history(state,t,12) == 'reactivated'
    assert history(state,t+1) == 'continuing'
    assert history(state,t,11) == 'newcomer'
    assert history(active(t)|1,t) == 'converting'
    posts = {'x':Post('op',0,3,1,1,1),'y':Post('op',1,0,WEEK+1,0,0)}
    linked = {'x':[(1,'b','a',True),(1,'a','a',True),(DAY,'c','a',False)]}
    _,roles,times = summarize(posts,linked,{'op':1<<t,'a':state},t,0,2)
    row = next(r for r in roles if r['rule']=='main' and r['role']=='reactivated' and r['cohort']=='new')
    assert row['accounts']==1 and row['comments']==3 and row['first_per_post']==.5
    assert sum(r['comments'] for r in times if not r['intensity'])==2
    assert sum(r['prior_days'] for r in times)==1
    assert ratio(0,0) is None


def test_reversal_and_null() -> None:
    """Allow either sign and undefined shares."""
    for first,gap in [(0,-100),(1,0),(2,100)]:
        rows=list(role_rows({'reactivated':{'a':[2,first]},'continuing':{'b':[2,2-first]}},2))
        assert rows[1]['gap_pp']==gap
    assert next(role_rows({},0))['gap_pp'] is None


def test_symmetric_decomposition() -> None:
    """A doubling of production alone doubles reach. Reversing time negates contributions."""
    import numpy as np
    from src.reply_contrasts import components

    p = np.array([100,100])
    c = np.array([[10]*4,[20]*4])
    f = c//2
    assert np.isclose(components(p,c,f)['production'],20)
    assert np.isclose(components(p,c,f)['mix'],0)
    c[0,0] += 5
    for key in ['production','mix','yield']:
        assert np.isclose(components(p,c,f)[key],-components(p,c[::-1],f[::-1])[key])
    assert not components(p,c*0,f*0)['supported']


def test_overlap_uses_only_shared_ages() -> None:
    """Two age bins have opposite gaps. Only the smaller counts supply weight."""
    import pandas as pd
    from src.reply_contrasts import standardized

    data = pd.DataFrame([
        ('reactivated',0,1,2),('continuing',0,0,9),
        ('reactivated',1,0,3),('continuing',1,1,1),
        ('continuing',2,1,50)
    ],columns=['role','age_bin','first','comments']).assign(
        sample='health',subreddit='fixture',month='2025-05',cohort='new')
    row = standardized(data,'others',['age_bin']).iloc[0]
    assert row.weight == 3 and row.gap_n == 5 and row.other_n == 60
    assert row.difference == pytest.approx(100/3)
