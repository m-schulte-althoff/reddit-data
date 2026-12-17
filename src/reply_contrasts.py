"""Summarize order by respondent history without treating comments as independent trials."""
from __future__ import annotations

import logging
from itertools import permutations

import numpy as np
import pandas as pd

from src.reply_functions import OUT, ROLES, WINDOWS

CASES = ('BPD', 'STD', 'SuicideWatch', 'dementia')
KEY = ['sample', 'subreddit', 'cohort']
CELL = [*KEY, 'month']
COUNTS = ['accounts', 'comments', 'first', 'later', 'starters', 'account_sum', 'single', 'five_plus']
MEASURES = ['any_endpoint', 'any_7d', 'external_endpoint', 'other_endpoint', 'external_7d', 'covered']


def read(name: str) -> pd.DataFrame:
    """Distinguish temporal checks in discovery forums from new forums."""
    data = pd.read_csv(OUT / f'round2-{name}.csv')
    data['year'] = data.month.str[:4]
    data['sample'] = data.community_type.mask(data.subreddit.isin(CASES), 'pilot')
    return data


def standardized(timing: pd.DataFrame, comparator: str, strata: list[str]) -> pd.DataFrame:
    """Standardize first fractions to the overlap distribution of eligible comments."""
    data = timing if comparator == 'others' else timing[timing.role.isin(['reactivated', comparator])]
    keys = [*CELL, *strata]
    groups = data.assign(gap=data.role.eq('reactivated'), starts=data['first']*data.comments)
    sums = groups.groupby([*keys, 'gap'])[['comments', 'starts']].sum().unstack('gap', fill_value=0)
    counts = sums.comments
    weights = counts.min(axis=1)
    rates = sums.starts / counts.replace(0, np.nan)
    pair = pd.DataFrame({'weight':weights, 'gap_n':counts[True], 'other_n':counts[False],
                         'gap_first':weights*rates[True], 'other_first':weights*rates[False]})
    totals = pair.groupby(level=CELL).sum()
    totals['difference'] = 100*(totals.gap_first-totals.other_first)/totals.weight.replace(0,np.nan)
    return totals.reset_index().assign(comparator=comparator, adjustment='+'.join(strata) or 'raw')


def components(posts: np.ndarray, comments: np.ndarray, first: np.ndarray) -> dict:
    """Attribute change symmetrically across six orders, holding absent yields undefined."""
    assert comments.shape == first.shape == (2,4) and (first <= comments).all()
    if (posts <= 0).any() or (comments <= 0).any():
        return {'supported':False}
    volume = comments.sum(axis=1) / posts
    mix = comments / comments.sum(axis=1,keepdims=True)
    yields = first / comments
    changes = np.zeros((3,4))
    for order in permutations(range(3)):
        indices = [0,0,0]
        before = volume[0]*mix[0]*yields[0]
        for j in order:
            indices[j] = 1
            v,m,y = indices
            after = volume[v]*mix[m]*yields[y]
            changes[j] += (after-before)*100/6
            before = after
    delta = 100*np.diff(first.sum(axis=1)/posts)[0]
    assert np.isclose(changes.sum(), delta)
    result = dict(supported=True, delta=delta)
    for name,row in zip(['production','mix','yield'],changes,strict=True):
        result[name] = row.sum()
        for role, value in zip(ROLES,row,strict=True):
            result[name+'_'+role] = value
    return result


def pooled(data: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Compute ratios of sums, keeping the forum-month-cohort as account boundary."""
    sums = data.groupby([*keys,'role'])[['posts',*COUNTS]].sum()
    for k in ('accounts','comments','first','later'):
        sums[k+'_share'] = sums[k] / sums[k].groupby(level=keys).transform('sum').replace(0,np.nan)
    sums['gap_pp'] = 100*(sums.first_share-sums.later_share)
    sums['q'] = sums['first']/sums.comments.replace(0,np.nan)
    sums['per_post'] = sums['first']/sums.posts.replace(0,np.nan)
    for field in ('first','comments','starters','account_sum','single','five_plus'):
        sums[field+'_per_account'] = sums[field]/sums.accounts.replace(0,np.nan)
    return sums.reset_index()


def decompose(data: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Pool within year before decomposing. Retain unsupported groups in the output."""
    results = []
    for key, frame in data.groupby(keys):
        sums = frame.groupby(['year','role'])[['posts','comments','first']].sum()
        assert sums.posts.groupby(level=0).nunique().eq(1).all()
        posts = sums.posts.groupby(level=0).max().to_numpy()
        c, f = [sums[col].unstack()[list(ROLES)].to_numpy() for col in ('comments','first')]
        results.append(dict(zip(keys,key,strict=True), **components(posts,c,f)))
    return pd.DataFrame(results)


def main() -> None:
    """Verify nested counts, stage order and alignment before publishing contrasts."""
    reception = read('thread-reception')
    roles = read('role-functions')
    timing = read('role-timing')
    assert set(reception.month)==set(WINDOWS)
    assert len(reception)==74*4*2*3 and not reception.duplicated([*CELL,'rule']).any()
    assert len(roles)==74*4*2*3*4 and not roles.duplicated([*CELL,'rule','role']).any()
    assert not timing.duplicated([*CELL,'role','age_bin','intensity','first']).any()
    assert (roles['first']+roles.later).eq(roles.comments).all()
    assert (roles.groupby([*CELL,'rule']).gap_pp.sum().abs()<1e-8).all()
    for prefix,n in [('day',7),('utc',4)]:
        assert timing[[prefix+str(i) for i in range(n)]].sum(axis=1).eq(timing.comments).all()
    order = timing.assign(starts=timing['first']*timing.comments).groupby([*CELL,'role'])[['comments','starts']].sum()
    primary = roles[roles.rule.eq('main')].set_index([*CELL,'role'])
    assert np.array_equal(primary[['comments','first']], order.reindex(primary.index,fill_value=0))
    reception['negative'] = reception.get('negative',0)
    assert reception[['comments','auto','self','missing','unknown_op_comments','after_week_in_frame',
                      'negative']].sum(axis=1).eq(reception.linked).all()
    known = reception[reception.cohort.ne('unknown')].copy()
    for low,high in [('covered','external_7d'),('covered','other_endpoint'),('external_7d','any_7d'),
                     ('external_7d','external_endpoint'),('any_7d','any_endpoint'),('other_endpoint','external_endpoint'),
                     ('external_endpoint','any_endpoint'),('any_endpoint','posts'),('direct_first','covered')]:
        assert known[low].le(known[high]).all()
    for rule,frame in roles.groupby('rule'):
        truth = known[known.rule.eq('both12' if rule=='both12' else 'main')].set_index(CELL).sort_index()
        totals = frame.groupby(CELL).agg({'posts':'mean','first':'sum','comments':'sum'})
        assert truth.index.equals(totals.index)
        assert np.array_equal(totals,truth[['posts','covered','comments']])
    for name,keys in [('forum',['community_type','subreddit','year','rule','cohort']),
                      ('group',['community_type','year','rule','cohort'])]:
        counts = known.groupby(keys)[['posts','comments',*MEASURES]].sum()
        rates = counts[MEASURES].div(counts.posts.replace(0,np.nan),axis=0)
        counts.join(rates.add_suffix('_rate')).to_csv(OUT/f'round2-coverage-{name}.csv')
        if name == 'forum':
            rates.groupby(level=['community_type','year','rule','cohort']).mean().to_csv(OUT/'round2-coverage-equal.csv')
    keys = ['sample','cohort','rule']
    by_forum = pooled(roles,[*keys,'subreddit'])
    by_forum.to_csv(OUT/'round2-forum-functions.csv',index=False)
    by_forum.groupby([*keys,'role']).mean(numeric_only=True).to_csv(OUT/'round2-equal-functions.csv')
    pooled(roles,keys).to_csv(OUT/'round2-pooled-functions.csv',index=False)
    combined = roles.assign(sample=roles.community_type)
    pooled(combined,[*keys,'year']).to_csv(OUT/'round2-annual-functions.csv',index=False)
    decompose(combined,keys).to_csv(OUT/'round2-coverage-components.csv',index=False)
    decompose(roles,[*keys,'subreddit']).to_csv(OUT/'round2-forum-components.csv',index=False)
    contrasts = pd.concat([standardized(timing,comp,cols) for comp in ['others','continuing']
                           for cols in [[],['age_bin'],['age_bin','intensity']]],ignore_index=True)
    contrasts.to_csv(OUT/'round2-standardized.csv',index=False)
    summary = contrasts.groupby(['sample','cohort','comparator','adjustment','subreddit']).agg(
        mean_pp=('difference','mean'), windows=('difference','count'), overlap=('weight','sum'),
        gap_n=('gap_n','sum'), other_n=('other_n','sum'))
    summary.to_csv(OUT/'round2-standardized-forums.csv')
    logging.info('Reconciled %d respondent cells and %d timing bins',len(roles),len(timing))


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(message)s')
    main()
