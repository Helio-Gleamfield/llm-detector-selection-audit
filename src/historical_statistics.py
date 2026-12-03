"""Offline three-arm analysis. No network, API clients, or paid operations.

Unit: file after averaging planned repeats. Complete paired files for behavior;
the common complete, all-candidate AP-eligible subset for utility. Bootstrap
resamples whole dependence groups within source, preserving source group counts.
Unequal cluster sizes can change source file counts, as cluster sampling requires.
"""
import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

COMPONENTS=('global_candidate_mix_component','between_source_component','within_source_matching_component')
ARM_ALIASES={'named_robust_global':'R','named_rolling_mad':'M','neutral_no_example':'N'}
R='robust_global'
M='rolling_mad'


def decompose(ap, weights, sources):
    ap=np.asarray(ap,float); weights=np.asarray(weights,float); sources=np.asarray(sources)
    if ap.shape!=weights.shape or ap.ndim!=2 or not len(ap):
        raise ValueError('Nonempty aligned AP and file choice probability matrices required')
    if not np.isfinite(ap).all() or not np.allclose(weights.sum(1),1):
        raise ValueError('Finite AP and normalized file choice probabilities required')
    actual=float(np.mean(np.sum(ap*weights,axis=1)))
    uniform=float(ap.mean()); global_mix=float(ap.mean(0)@weights.mean(0))
    source_mix=sum(float(np.mean(sources==s))*float(ap[sources==s].mean(0)@weights[sources==s].mean(0)) for s in sorted(set(sources)))
    result=dict(actual_AP=actual,uniform_AP=uniform,global_frequency_expected_AP=global_mix,
        source_frequency_expected_AP=source_mix,total_gain_over_uniform=actual-uniform,
        global_candidate_mix_component=global_mix-uniform,between_source_component=source_mix-global_mix,
        within_source_matching_component=actual-source_mix)
    if not np.isclose(result['total_gain_over_uniform'],sum(result[k] for k in COMPONENTS),atol=1e-12):
        raise AssertionError('Utility decomposition identity failed')
    return result


def bootstrap_indices(sources, groups, resamples=2000, seed=20261104):
    """Paired source-stratified cluster bootstrap; group IDs must be source scoped.

    Group IDs shared across sources are rejected, rather than silently splitting
    known dependence. Use a scientifically justified joint grouping before freeze.
    """
    if len(sources)!=len(groups):raise ValueError('Unaligned source/group metadata')
    membership=defaultdict(list); strata=defaultdict(list); group_source={}
    for i,(s,g) in enumerate(zip(sources,groups)):
        if g in group_source and group_source[g]!=s:raise ValueError('Dependence group crosses source strata: '+str(g))
        group_source[g]=s; membership[g].append(i)
        if g not in strata[s]:strata[s].append(g)
    rng=np.random.default_rng(seed); samples=[]
    for _ in range(resamples):
        indices=[]
        for s in sorted(strata):
            keys=strata[s]
            for pick in rng.integers(0,len(keys),len(keys)):indices.extend(membership[keys[pick]])
        samples.append(np.array(indices,dtype=int))
    return samples


def summary(values, samples, groups):
    values=np.asarray(values,float)
    if not len(values):return dict(mean=None,ci95=None,n_files=0,n_groups=0)
    estimates=[float(values[ix].mean()) for ix in samples]
    return dict(mean=float(values.mean()),ci95=np.quantile(estimates,[.025,.975]).tolist(),
        n_files=len(values),n_groups=len(set(groups)))


def arm_of(job):
    value=job.get('arm',job.get('example_variant'))
    return ARM_ALIASES.get(value,value)


def outcomes(jobs, records, by):
    planned={j['job_id']:j for j in jobs}
    if len(planned)!=len(jobs):raise ValueError('Duplicate job IDs')
    logical=[(j['series_id'],arm_of(j),j['repeat']) for j in jobs]
    if len(logical)!=len(set(logical)):raise ValueError('Duplicate logical file/arm/repeat')
    attempts=defaultdict(dict); successes={}; initial={}; cost=0.; statuses=Counter()
    for record in records:
        if record.get('event') not in ('dispatch','result'):continue
        jid=record['job_id']
        if jid not in planned:raise ValueError('Ledger contains unplanned paid task')
        job=planned[jid]
        for field in ('series_id','repeat','arm','example_variant','payload_hash','order_id','experiment_id','level','thinking'):
            if field in record and field in job and record[field]!=job[field]:raise ValueError('Frozen identity mismatch: '+field)
        aid=record.get('attempt_id',jid)
        events=attempts[jid].setdefault(aid,{})
        kind=record['event']
        if kind in events and events[kind]!=record:raise ValueError('Conflicting duplicate attempt event')
        events[kind]=record
    for jid,aa in attempts.items():
        initial[jid]=next(iter(aa.values())).get('result',{}).get('status')=='ok'
        for event in aa.values():
            result=event.get('result'); dispatch=event.get('dispatch',{})
            # Unknown requests keep their full reservation. All attempts count,
            # including errors; do not assume an HTTP error was free.
            charge=(result or {}).get('charged_upper_usd',dispatch.get('reserve_usd'))
            if charge is None:raise ValueError('Attempt has no cost or conservative reservation')
            cost+=float(charge)
            if result:
                statuses[result.get('status','unknown')]+=1
                if result.get('status')=='ok':
                    if result.get('chosen_id') not in by[planned[jid]['series_id']]['ap']:raise ValueError('Illegal chosen operator')
                    successes.setdefault(jid,result['chosen_id'])
    n=len(jobs); started=len(attempts)
    return successes,dict(expected_tasks=n,started_tasks=started,missing_tasks=n-started,
        first_attempt_valid_tasks=sum(initial.values()),first_attempt_valid_rate_planned=sum(initial.values())/n if n else None,
        first_attempt_valid_rate_started=sum(initial.values())/started if started else None,
        first_valid_tasks=len(successes),first_valid_coverage=len(successes)/n if n else None,
        all_attempts=sum(map(len,attempts.values())),unresolved_attempts=sum('result' not in e for aa in attempts.values() for e in aa.values()),
        status_counts=dict(statuses),all_attempt_cost_upper_usd=cost)


def analyze(rows,jobs,records,resamples=2000,seed=20261104):
    by={r['series_id']:r for r in rows}
    if len(by)!=len(rows):raise ValueError('Duplicate performance files')
    arms=sorted(set(arm_of(j) for j in jobs))
    if set(arms)!={'R','M','N'}:raise ValueError('Expected the protocol three arms R/M/N')
    success,reliability=outcomes(jobs,records,by)
    cells=defaultdict(list)
    for job in jobs:cells[job['series_id'],arm_of(job)].append(job)
    ids=sorted(set(j['series_id'] for j in jobs))
    for sid in ids:
        repeat_sets=[set(j['repeat'] for j in cells[sid,arm]) for arm in arms]
        if any(x!={0,1} for x in repeat_sets):raise ValueError('Exactly frozen repeats zero and one required in all arms')
    choices={key:[success[j['job_id']] for j in value if j['job_id'] in success] for key,value in cells.items()}
    complete=[sid for sid in ids if all(len(choices[sid,arm])==len(cells[sid,arm]) for arm in arms)]
    ops=sorted(rows[0]['ap'])
    if any(set(r['ap'])!=set(ops) for r in rows):raise ValueError('Candidate AP keys differ')
    if R not in ops or M not in ops:raise ValueError('Missing contrast operator')
    eligible=[sid for sid in complete if all(by[sid]['ap'][op] is not None and np.isfinite(by[sid]['ap'][op]) for op in ops)]
    def metadata(sids):
        sources=[by[s].get('domain',by[s].get('source')) for s in sids]
        groups=[by[s].get('group_id') or str(sources[i])+'/'+str(by[s].get('subject_id') or by[s].get('record_id') or by[s].get('session_id') or s) for i,s in enumerate(sids)]
        return sources,groups,bootstrap_indices(sources,groups,resamples,seed)
    def describe(selected):
        sids=[s for s in complete if s in selected]; apids=[s for s in eligible if s in selected]
        sources,groups,samples=metadata(sids)
        rates={arm:{op:np.array([choices[s,arm].count(op)/len(choices[s,arm]) for s in sids]) for op in ops} for arm in arms}
        cR=rates['R'][R]-rates['M'][R]; cM=rates['M'][M]-rates['R'][M]
        report=dict(n_planned_files=len(selected),n_complete_behavior=len(sids),n_ap_common=len(apids),
            primary_T=summary(.5*(cR+cM),samples,groups),
            primary_components=dict(robust_direction=summary(cR,samples,groups),rolling_direction=summary(cM,samples,groups)),
            neutral_choice_contrasts={arm:{op:summary(rates[arm][op]-rates['N'][op],samples,groups) for op in (R,M)} for arm in ('R','M')},
            choice_rates={arm:{op:summary(rates[arm][op],samples,groups) for op in ops} for arm in arms})
        if all('range_f1' in by[s] for s in sids):
            report['range_f1']={arm:summary(np.array([np.mean([by[s]['range_f1'][op] for op in choices[s,arm]]) for s in sids]),samples,groups) for arm in arms}
        ss,gg,bb=metadata(apids); mat=np.array([[by[s]['ap'][op] for op in ops] for s in apids])
        report['utility']={}; arm_ap={}
        for arm in arms:
            if not apids:report['utility'][arm]=None;continue
            w=np.array([[choices[s,arm].count(op)/len(choices[s,arm]) for op in ops] for s in apids])
            aa=(mat*w).sum(1);arm_ap[arm]=aa
            dec=decompose(mat,w,ss)
            boot=[decompose(mat[ix],w[ix],np.asarray(ss)[ix]) for ix in bb]
            report['utility'][arm]=dict(AP=summary(aa,bb,gg),
                AP_minus_robust=summary(aa-mat[:,ops.index(R)],bb,gg),
                AP_minus_development_fixed_IF=summary(aa-mat[:,ops.index('isolation_forest')],bb,gg) if 'isolation_forest' in ops else None,
                oracle_regret=summary(mat.max(1)-aa,bb,gg),
                decomposition={k:dict(mean=v,ci95=np.quantile([d[k] for d in boot],[.025,.975]).tolist()) for k,v in dec.items()})
        report['paired_AP_contrasts']={f'{a}_minus_{b}':summary(arm_ap[a]-arm_ap[b],bb,gg) for a,b in [('R','M'),('R','N'),('M','N')] } if apids else {}
        return report
    per_source={source:describe([s for s in ids if by[s].get('domain',by[s].get('source'))==source]) for source in sorted(set(by[s].get('domain',by[s].get('source')) for s in ids))}
    nonsynthetic=[s for s in ids if not by[s].get('is_synthetic',False) and by[s].get('domain',by[s].get('source'))!='GutenTAG']
    return dict(schema='flash_external_analysis.v1',resamples=resamples,seed=seed,
        interpretation='T is output behavior sensitivity. Three utility components are descriptive. Within-source matching gain does not represent all adaptation. CIs are conditional on the selected sources, not unseen-domain coverage; few or single dependence groups limit uncertainty estimation.',
        bootstrap='Whole dependence groups within source; paired arms; average repeats within file first; cluster counts per source fixed; file counts may vary for unequal clusters.',
        reliability=reliability,overall=describe(ids),by_source=per_source,exclude_synthetic=describe(nonsynthetic),
        incomplete_file_ids=sorted(set(ids)-set(complete)),undefined_ap_file_ids=sorted(set(complete)-set(eligible)))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--performance',type=Path,required=True);p.add_argument('--plan',type=Path,required=True)
    p.add_argument('--ledger',type=Path,required=True);p.add_argument('--cohort',type=Path)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--resamples',type=int,default=2000)
    args=p.parse_args()
    rows=json.loads(args.performance.read_text(encoding='utf-8-sig'));plan=json.loads(args.plan.read_text(encoding='utf-8-sig'))
    if args.cohort:
        cohort=json.loads(args.cohort.read_text(encoding='utf-8-sig'))
        members=cohort if isinstance(cohort,list) else cohort.get('series',cohort.get('files',cohort.get('selected',[])))
        meta={r['series_id']:r for r in members}
        rows=[dict(r,**{k:v for k,v in meta.get(r['series_id'],{}).items() if k!='ap'}) for r in rows]
    records=[json.loads(line) for line in args.ledger.read_text(encoding='utf-8-sig').splitlines() if line.strip()] if args.ledger.exists() else []
    result=analyze(rows,plan['jobs'],records,resamples=args.resamples)
    result['input_sha256']={str(path.resolve()):hashlib.sha256(path.read_bytes()).hexdigest() for path in (args.performance,args.plan,args.cohort,args.ledger,Path(__file__)) if path and path.exists()}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')


if __name__=='__main__':main()
