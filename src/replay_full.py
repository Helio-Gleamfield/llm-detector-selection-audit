"""Replay full-manuscript derived numerical evidence offline, without fitting.

Requires numpy (tested with 2.2.6); uses no web/API/credentials/raw signals.
python -B src/replay_full.py [--data-dir data/historical] [--output reports/replay_full.json]
"""
from __future__ import annotations
import argparse, csv, hashlib, itertools, json, math
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import historical_statistics as historical

ROOT=Path(__file__).resolve().parents[1]
OPS=frozenset(('robust_global','rolling_z','rolling_mad','knn_distance','lof','isolation_forest','pca_reconstruction'))
STATUSES=frozenset(('VALID','INVALID','UNKNOWN','NOT_SENT','INCOMPLETE'))
MODELS=('qwen3.8-max-0902','glm-5.3','kimi-k3.1-pro','MiniMax-M2.5')
CHECKS=[]

class EvidenceError(ValueError):pass

def require(condition,message):
    if not condition:raise EvidenceError(message)

def canonical(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()

def load(path):
    def unique(pairs):
        out={}
        for k,v in pairs:
            require(k not in out,'duplicate JSON key');out[k]=v
        return out
    def invalid(v):raise EvidenceError('nonfinite JSON '+v)
    return json.loads(Path(path).read_text(encoding='utf-8-sig'),object_pairs_hook=unique,parse_constant=invalid)

def check(label,actual,expected,cohort='',method='RECOMPUTED',tol=1e-12):
    def equal(a,b):
        if isinstance(a,dict):return isinstance(b,dict) and set(a)==set(b) and all(equal(a[k],b[k]) for k in a)
        if isinstance(a,(list,tuple)):return isinstance(b,(list,tuple)) and len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
        if type(a) in (int,float) and type(b) in (int,float):return math.isfinite(a) and math.isfinite(b) and abs(a-b)<=tol
        return type(a)==type(b) and a==b
    ok=equal(actual,expected)
    CHECKS.append({'metric':label,'status':'PASS' if ok else 'FAIL','cohort':cohort,'method':method,'actual':actual,'expected':expected,'absolute_tolerance':tol})
    require(ok,'numeric mismatch: '+label)

def rows_by_id(rows,expected_n=None):
    require(isinstance(rows,list) and rows,'nonempty row cohort required')
    result={}
    for r in rows:
        sid=r.get('id');require(isinstance(sid,str) and sid not in result,'duplicate or invalid row id')
        require(isinstance(r.get('source'),str) and isinstance(r.get('group'),str),'source/group missing')
        ap=r.get('ap');require(isinstance(ap,dict) and set(ap)==OPS,'exact seven-candidate AP keys required')
        require(all(v is None or type(v) in (int,float) and math.isfinite(v) and 0<=v<=1 for v in ap.values()),'invalid AP value')
        defined=all(v is not None for v in ap.values())
        require(r.get('AP_defined') is defined,'AP eligibility disagrees with AP table')
        require(defined or all(v is None for v in ap.values()),'partial candidate AP missingness is unsupported')
        result[sid]=r
    require(expected_n is None or len(result)==expected_n,'wrong cohort size')
    group_sources={}
    for r in rows:
        require(r['group'] not in group_sources or group_sources[r['group']]==r['source'],'group crosses source strata')
        group_sources[r['group']]=r['source']
    return result

def slots_by_key(slots,by,arms,repeats):
    require(len(slots)==len(by)*len(arms)*len(repeats),'all planned slots must be retained')
    out={}
    for s in slots:
        key=(s.get('id'),s.get('arm'),s.get('repeat'))
        require(key[0] in by and key[1] in arms and key[2] in repeats and key not in out,'duplicate or unplanned slot')
        require(s.get('status') in STATUSES,'unknown legal missing status')
        if s['status']=='VALID':
            require(s.get('choice') in OPS and s.get('attempted') is True,'valid choice illegal or unattempted')
        else:require(s.get('choice') is None,'missing choice must be null')
        if s.get('operator_order') is not None:require(set(s['operator_order'])==OPS and len(s['operator_order'])==7,'invalid candidate order')
        out[key]=s
    require(set(out)==set(itertools.product(by,arms,repeats)),'missing planned cohort slot')
    return out

def fixed_count_max(rows,counts,repeats=1):
    """Exact capacitated assignment via a standard-library Hungarian solver.

    Expand each file into repeat slots and each candidate into its required count.
    No observed assignment or saved bound enters the optimization.
    """
    require(rows and repeats>0,'empty allocation problem')
    require(all(k in OPS and type(v) is int and v>=0 for k,v in counts.items()),'invalid count profile')
    require(sum(counts.values())==repeats*len(rows),'count allocation denominator mismatch')
    rr=[r for r in rows for _ in range(repeats)]
    columns=[op for op in sorted(counts) for _ in range(counts[op])]
    cost=[[-r['ap'][op] for op in columns] for r in rr];n=len(rr)
    require(all(math.isfinite(v) for r in cost for v in r),'allocation AP must be defined')
    u=[0.]*(n+1);v=[0.]*(n+1);p=[0]*(n+1);way=[0]*(n+1)
    for i in range(1,n+1):
        p[0]=i;j0=0;minv=[math.inf]*(n+1);used=[False]*(n+1)
        while True:
            used[j0]=True;i0=p[j0];delta=math.inf;j1=0
            for j in range(1,n+1):
                if not used[j]:
                    cur=cost[i0-1][j-1]-u[i0]-v[j]
                    if cur<minv[j]:minv[j]=cur;way[j]=j0
                    if minv[j]<delta:delta=minv[j];j1=j
            for j in range(n+1):
                if used[j]:u[p[j]]+=delta;v[j]-=delta
                else:minv[j]-=delta
            j0=j1
            if p[j0]==0:break
        while True:
            j1=way[j0];p[j0]=p[j1];j0=j1
            if j0==0:break
    return math.fsum(rr[p[j]-1]['ap'][columns[j-1]] for j in range(1,n+1))/n

def mean(v):
    require(bool(v),'empty mean');return math.fsum(v)/len(v)

def bounds(slot,row):
    ap=row['ap'];require(row['AP_defined'],'null AP is excluded, never zero-filled')
    return (ap[slot['choice']],)*2 if slot['status']=='VALID' else (min(ap.values()),max(ap.values()))

def cell_stats(rows,slots,arms,repeats):
    by=rows_by_id(rows);lookup=slots_by_key(slots,by,arms,repeats);out={}
    for arm in arms:
        lo=[];hi=[];choices=[]
        for sid,r in by.items():
            for rep in repeats:
                s=lookup[sid,arm,rep];a,b=bounds(s,r);lo.append(a);hi.append(b)
                if s['status']=='VALID':choices.append(s['choice'])
        out[arm]={'lower':mean(lo),'upper':mean(hi),'point':mean(lo) if len(choices)==len(lo) else None,'valid':len(choices),'counts':dict(Counter(choices))}
        if len(choices)==len(lo):
            ops=sorted(OPS);mat=np.array([[r['ap'][op] for op in ops] for r in rows])
            w=np.array([[sum(lookup[r['id'],arm,rep]['choice']==op for rep in repeats)/len(repeats) for op in ops] for r in rows])
            out[arm]['decomposition']=historical.decompose(mat,w,[r['source'] for r in rows])
    return out,lookup

def contrast_bounds(rows,lookup,a,b,repeats):
    lows=[];highs=[];signs=Counter()
    for r in rows:
        aa=[bounds(lookup[r['id'],a,k],r) for k in repeats];bb=[bounds(lookup[r['id'],b,k],r) for k in repeats]
        lo=mean([x[0] for x in aa])-mean([x[1] for x in bb]);hi=mean([x[1] for x in aa])-mean([x[0] for x in bb])
        lows.append(lo);highs.append(hi)
        if all(lookup[r['id'],arm,k]['status']=='VALID' for arm in (a,b) for k in repeats):signs['positive' if lo>0 else 'negative' if lo<0 else 'zero']+=1
    return {'lower':mean(lows),'upper':mean(highs),'point':mean(lows) if sum(signs.values())==len(rows) else None,'signs':dict(signs)}

def walk_compare(prefix,actual,reference,cohort=''):
    if isinstance(reference,dict):
        require(isinstance(actual,dict),'reference shape mismatch '+prefix)
        for k,v in reference.items():require(k in actual,'reference key missing '+prefix+'/'+k);walk_compare(prefix+'/'+k,actual[k],v,cohort)
    else:check(prefix,actual,reference,cohort)

def replay_historical(data,expected):
    rows=data['external_rows'];by=rows_by_id(rows,32);require(sum(r['AP_defined'] for r in rows)==22,'wrong AP22 eligibility')
    native_rows=[{'series_id':r['id'],'domain':r['source'],'group_id':r['group'],'is_synthetic':r['synthetic'],'ap':r['ap']} for r in rows]
    results={}
    for model,config in data['historical'].items():
        ss=config['slots'];lookup=slots_by_key(ss,by,('R','M','N'),(0,1));jobs=[];records=[]
        for i,s in enumerate(ss):
            jid=str(i);jobs.append({'job_id':jid,'series_id':s['id'],'arm':s['arm'],'repeat':s['repeat']})
            if s['attempted']:
                records.append({'event':'dispatch','job_id':jid,'reserve_usd':0})
                if s['status'] not in ('UNKNOWN','NOT_SENT'):
                    records.append({'event':'result','job_id':jid,'status':'ok' if s['status']=='VALID' else 'invalid','chosen_id':s['choice'],'charged_upper_usd':0})
        # The imported frozen estimator uses only derived AP, choices and groups.
        actual=historical.analyze(native_rows,jobs,records,resamples=data['bootstrap']['resamples'],seed=data['bootstrap']['seed'])
        reference=expected['historical/'+model]
        for scope in ['overall','exclude_synthetic']:walk_compare('historical/'+model+'/'+scope,actual[scope],reference[scope],scope)
        for source,r in reference['by_source'].items():walk_compare('historical/'+model+'/by_source/'+source,actual['by_source'][source],r,source)
        counts=Counter(s['status'] for s in ss)
        check('historical/'+model+'/planned_slots',len(ss),expected['historical_validity'][model]['planned'],'external32/192')
        check('historical/'+model+'/valid_slots',counts['VALID'],expected['historical_validity'][model]['valid'],'external32/192')
        results[model]={'status_counts':dict(counts),'overall':actual['overall'],'real':actual['exclude_synthetic']}
        if model in expected['count']:
            for scope,selected in [('all22',[r for r in rows if r['AP_defined']]),('real16',[r for r in rows if r['AP_defined'] and not r['synthetic']])]:
                require(all(lookup[r['id'],'N',rep]['status']=='VALID' for r in selected for rep in (0,1)),'neutral allocation cohort must be complete')
                counts=Counter(lookup[r['id'],'N',rep]['choice'] for r in selected for rep in (0,1));ref=expected['count'][model][scope]
                actual_ap=mean([r['ap'][lookup[r['id'],'N',rep]['choice']] for r in selected for rep in (0,1)])
                ub=fixed_count_max(selected,counts,2)
                source_ub=math.fsum(len(rr)/len(selected)*fixed_count_max(rr,Counter(lookup[r['id'],'N',rep]['choice'] for r in rr for rep in (0,1)),2) for src in sorted({r['source'] for r in selected}) for rr in [[r for r in selected if r['source']==src]])
                metrics={'actual_AP':actual_ap,'global_fixed_count_oracle/AP':ub,'source_fixed_count_oracle_AP':source_ub,'IF_AP':mean([r['ap']['isolation_forest'] for r in selected]),'uniform_AP':mean([mean(list(r['ap'].values())) for r in selected]),'full_pool_oracle_AP':mean([max(r['ap'].values()) for r in selected])}
                for key,value in metrics.items():
                    target=ref
                    for part in key.split('/'):target=target[part]
                    check('count/'+model+'/'+scope+'/'+key,value,target,scope,'EXACT_COUNT_ASSIGNMENT' if 'oracle' in key else 'RECOMPUTED')
                require(actual_ap<=ub+1e-12 and ub<=metrics['full_pool_oracle_AP']+1e-12,'upper-bound ordering failed')
    return results

def replay_old8(data,reference):
    pilot=data['pilot'];rows=pilot['rows'];require(len(rows)==8,'pilot needs eight files')
    cells,lookup=cell_stats(rows,pilot['slots'],('FN','FE','MN','ME'),(0,1))
    delta=contrast_bounds(rows,lookup,'FN','MN',(0,1));ref=reference['pilot']
    check('pilot/status_counts',dict(Counter(s['status'] for s in pilot['slots'])),{'VALID':ref['status_counts']['valid'],'INVALID':ref['status_counts']['malformed']},'pilot8/64')
    check('pilot/V_N/lower',delta['lower'],ref['V_N']['finite_lower'],'pilot8/64');check('pilot/V_N/upper',delta['upper'],ref['V_N']['finite_upper'],'pilot8/64')
    for arm,c in cells.items():check('pilot/'+arm+'/valid',c['valid'],ref['cell_valid'][arm],'pilot8/64')
    fallback={}
    for example in ('N','E'):
        valid=[];failed=[]
        for r in rows:
            for k in (0,1):
                f=lookup[r['id'],'F'+example,k];m=lookup[r['id'],'M'+example,k]
                fv=r['ap'][f['choice']] if f['status']=='VALID' else r['ap']['isolation_forest'];mv=r['ap'][m['choice']] if m['status']=='VALID' else r['ap']['isolation_forest']
                (valid if f['status']=='VALID' else failed).append((fv-mv)/16)
        fallback[example]={'valid_full_contribution':math.fsum(valid),'failed_full_IF_contribution':math.fsum(failed),'total':math.fsum(valid+failed)}
    walk_compare('pilot/fallback',fallback,reference['fallback'],'pilot8/64')
    known=data['known8'];kc,kl=cell_stats(known['rows'],known['slots'],('FN','MN'),(0,));kd=contrast_bounds(known['rows'],kl,'FN','MN',(0,))
    proof=known['masked_protocol_attestation'];require(hashlib.sha256(canonical(proof['normalized_masked_template'])).hexdigest()==proof['normalized_messages_sha256'],'masked null-template hash mismatch')
    check('known8/full_minus_masked',kd['point'],reference['known8']['primary']['V_N_realized_fixed_cohort'],'known8/16')
    for arm,c in kc.items():
        check('known8/'+arm+'/AP',c['point'],reference['known8']['cells'][arm]['AP'],'known8/16')
        check('known8/'+arm+'/G',c['decomposition']['within_source_matching_component'],reference['known8']['cells'][arm]['G'],'known8/16')
    return {'pilot_cells':cells,'pilot_V_N':delta,'posthoc_fallback':fallback,'known8_cells':kc,'known8_delta':kd}

def policy_summary(rows,predictions):
    require(len(rows)==len(predictions),'saved prediction cohort mismatch')
    by={p['id']:p for p in predictions};require(len(by)==len(predictions) and set(by)=={r['id'] for r in rows},'saved predictions duplicate/missing rows')
    values=[];per_source=defaultdict(list)
    for r in rows:
        require(r['AP_defined'],'policy requires AP-defined cohort');p=by[r['id']];op=p['operator_id'];require(op in OPS,'invalid Ridge choice')
        # Verify the saved choice against all saved predicted scores and frozen tie order.
        order=['isolation_forest','robust_global','rolling_z','rolling_mad','knn_distance','lof','pca_reconstruction'];scores=p['predicted_AP_minus_IF'];require(set(scores)==OPS,'saved seven-output scores missing')
        best=max(scores.values());chosen=next(op for op in order if scores[op]>=best-1e-12);require(chosen==op,'Ridge choice does not match saved prediction/tie contract')
        ap=r['ap'];v={'AP':ap[op],'IF_AP':ap['isolation_forest'],'robust_AP':ap['robust_global'],'training_best_fixed_AP':ap[p['training_best_fixed']],'oracle_AP':max(ap.values()),'AP_minus_IF':ap[op]-ap['isolation_forest']}
        values.append(v);per_source[r['source']].append(v)
    macro={k:mean([v[k] for v in values]) for k in values[0]}
    source_macro={k:mean([mean([v[k] for v in vs]) for vs in per_source.values()]) for k in values[0]}
    return {'files':len(rows),'groups':len({r['group'] for r in rows}),'sources':len(per_source),'file_macro':macro,'source_macro':source_macro}

def replay_ridge(data,reference):
    ridge=data['ridge'];rows=rows_by_id(ridge['development_rows'],134);eligible=[r for r in rows.values() if r['AP_defined']];require(len(eligible)==123,'development AP-defined count must be123')
    require(len(ridge['outer_folds'])==8 and sum(f['test_rows'] for f in ridge['outer_folds'])==123,'outer folds incomplete')
    order=['isolation_forest','robust_global','rolling_z','rolling_mad','knn_distance','lof','pca_reconstruction']
    for fold in ridge['outer_folds']:
        grid=fold['inner_grid'];require({g['alpha'] for g in grid}=={.1,1.,10.,100.},'inner alpha grid changed')
        best=max(g['source_macro_selected_AP_minus_IF'] for g in grid)
        selected=max(g['alpha'] for g in grid if g['source_macro_selected_AP_minus_IF']>=best-1e-12)
        check('ridge/outer_alpha/'+fold['heldout_source'],selected,fold['chosen_alpha'],'outer LOSO','SAVED_INNER_GRID_SELECTION')
        held=[r for r in eligible if r['source']==fold['heldout_source']];require(len(held)==fold['test_rows'],'outer fold row denominator mismatch')
        train=[r for r in eligible if r['source']!=fold['heldout_source']];sources=sorted({r['source'] for r in train})
        values={op:mean([mean([r['ap'][op] for r in train if r['source']==s]) for s in sources]) for op in order}
        top=max(values.values());fixed=next(op for op in order if values[op]>=top-1e-12)
        require(all(p['training_best_fixed']==fixed for p in ridge['oof_predictions'] if p['source']==fold['heldout_source']),'outer best-fixed violates source-balanced training-only selection')
    result={'development_nested_LOSO':policy_summary(eligible,ridge['oof_predictions'])}
    er=data['external_rows'];pp=ridge['external_predictions'];known={r['id'] for r in data['known8']['rows']}
    for scope,rr in [('external_real16',[r for r in er if r['AP_defined'] and not r['synthetic']]),('external_mixed22',[r for r in er if r['AP_defined']]),('old8',[r for r in er if r['id'] in known])]:
        ids={r['id'] for r in rr};pred=[dict(p,id=p['series_id']) for p in pp if p['series_id'] in ids];result[scope]=policy_summary(rr,pred)
    for scope,rr in result.items():walk_compare('ridge/'+scope,rr,reference['ridge'][scope],scope)
    return result

def replay_mitdb(data,reference):
    study=data['mitdb22'];by=rows_by_id(study['rows'],22);eligible=[r for r in by.values() if r['AP_defined']];require(len(eligible)==11,'MITDB AP11 denominator mismatch')
    ids={s['id'] for s in study['slots']};require(len(ids)==8,'MITDB LLM eight subjects required')
    paired=[r for r in by.values() if r['id'] in ids];cells,lookup=cell_stats(paired,study['slots'],('full','masked'),(0,));delta=contrast_bounds(paired,lookup,'full','masked',(0,))
    require(all(lookup[r['id'],'full',0]['operator_order']==lookup[r['id'],'masked',0]['operator_order'] for r in paired),'MITDB within-record candidate order changed')
    result={}
    for scope,rows in [('all11',eligible),('all8',paired)]:
        ifap=mean([r['ap']['isolation_forest'] for r in rows]);rap=mean([r['ap'][r['ridge_choice']] for r in rows]);diff=mean([r['ap'][r['ridge_choice']]-r['ap']['isolation_forest'] for r in rows])
        ref=reference['mitdb22'][scope];refpol=ref.get('policies',ref)
        for name,val in [('fixed_IF',ifap),('frozen_Ridge',rap)]:check('mitdb/'+scope+'/'+name,val,refpol[name]['point_mean'],scope)
        contrast=ref.get('contrasts',ref);key='frozen_Ridge_minus_IF' if scope=='all8' else 'Ridge_minus_IF';check('mitdb/'+scope+'/Ridge_minus_IF',diff,contrast[key]['point_mean'],scope)
        result[scope]={'IF':ifap,'Ridge':rap,'Ridge_minus_IF':diff}
    ref=reference['mitdb22']['all8']
    for arm in ('full','masked'):check('mitdb/all8/'+arm,cells[arm]['point'],ref['policies'][arm]['point_mean'],'all8')
    check('mitdb/all8/full_minus_masked',delta['point'],ref['contrasts']['full_minus_masked']['point_mean'],'all8')
    signs=Counter('positive' if r['ap'][r['ridge_choice']]>r['ap']['isolation_forest'] else 'negative' if r['ap'][r['ridge_choice']]<r['ap']['isolation_forest'] else 'zero' for r in eligible)
    result['Ridge_minus_IF11_signs']=dict(signs);result['leave109']=mean([r['ap'][r['ridge_choice']]-r['ap']['isolation_forest'] for r in eligible if r['group']!='MITDB/109'])
    check('mitdb/all11/leave109',result['leave109'],reference['mitdb22']['leave109'],'AP11 minus109 /10')
    for arm in ('full','masked'):result[arm+'_completion_tokens']=sum(s['usage']['completion_tokens'] for s in study['slots'] if s['arm']==arm)
    result['full_minus_masked']=delta;return result

def replay_panel(data,reference):
    rows=data['panel']['rows'];require(len(rows)==8,'panel needs8')
    by={r['subject_id']:r for r in rows};require(len(by)==8,'panel duplicated subject')
    for r in rows:require(set(r['candidate_AP'])==OPS and all(type(v) in (int,float) and math.isfinite(v) and 0<=v<=1 for v in r['candidate_AP'].values()),'panel AP invalid')
    require([m['config']['model_id'] for m in data['panel']['models']]==list(MODELS),'exact four model IDs/order required')
    results=[]
    for model,ref in zip(data['panel']['models'],reference['panel']):
        m=model['config']['model_id'];require(m==ref['model_id'],'wrong panel model/order')
        require(len(model['slots'])==16,'panel planned slots changed');metrics=defaultdict(list);diffs=[];seen=set()
        for s in model['slots']:
            key=(s['subject_id'],s['condition']);require(key not in seen and key[0] in by and key[1] in ('full','masked'),'panel duplicate or invalid slot');seen.add(key)
            c=s['request_config'];require(c['model']==m and c.get('max_completion_tokens')==32768 and c.get('stream') is False,'panel configuration changed')
            fields={'model','max_completion_tokens','stream'}|({'response_format'} if m!='MiniMax-M2.5' else set())
            require(set(c)==fields and (m=='MiniMax-M2.5' or c['response_format']=={'type':'json_object'}),'panel unregistered native parameter')
            require(s['status'] in STATUSES,'panel illegal missing status')
            if s['status']=='VALID':require(s['operator_id'] in OPS and s['returned_model'] in model['config']['accepted_returned_models'] and s['finish_reason']=='stop','panel valid response violates contract')
            else:require(s['operator_id'] is None,'panel missing choice cannot be filled')
        for sid,r in by.items():
            ap=r['candidate_AP'];base=ap['isolation_forest'];ridge=ap[r['ridge_choice']];ends={}
            for arm in ('full','masked'):
                s=next(s for s in model['slots'] if s['subject_id']==sid and s['condition']==arm);ok=s['status']=='VALID'
                lo,hi=(ap[s['operator_id']],)*2 if ok else (min(ap.values()),max(ap.values()));ends[arm]=(lo,hi,ok)
                metrics[arm].append((lo,hi,ok));metrics[arm+'_minus_IF'].append((lo-base,hi-base,ok))
            f,b=ends['full'],ends['masked'];d=(f[0]-b[1],f[1]-b[0],f[2] and b[2]);metrics['full_minus_masked'].append(d)
            if d[2]:diffs.append(d[0])
            metrics['fixed_IF'].append((base,base,True));metrics['frozen_Ridge'].append((ridge,ridge,True))
        actual={}
        for k,v in metrics.items():
            lo=mean([x[0] for x in v]);hi=mean([x[1] for x in v]);observed=sum(x[2] for x in v)
            actual[k]={'planned_subjects':8,'observed_subjects':observed,'point_mean':lo if observed==8 else None,'lower':lo,'upper':hi,'range_type':'LEGAL_CANDIDATE_COMPLETION_RANGE','is_confidence_interval':False}
            check('panel/'+m+'/'+k,actual[k],ref['metrics'][k],'panel8','ALL8_LEGAL_COMPLETION')
        signs={'paired':len(diffs),'positive':sum(v>0 for v in diffs),'negative':sum(v<0 for v in diffs),'zero':sum(v==0 for v in diffs)}
        check('panel/'+m+'/observed_signs',signs,ref['observed_pair_signs'],'observed pairs')
        results.append({'model_id':m,'metrics':actual,'signs':signs,'valid_slots':sum(s['status']=='VALID' for s in model['slots']),'tokens':sum((s.get('usage') or {}).get('total_tokens',0) or 0 for s in model['slots'])})
    ss=[s for model in data['panel']['models'] for s in model['slots']];counts=Counter(s['status'] for s in ss)
    accounting={'planned_slots':len(ss),'dispatched':sum(s['status']!='NOT_SENT' for s in ss),'completed':sum(s['status'] in ('VALID','INVALID','INCOMPLETE') for s in ss),'valid':counts['VALID'],'invalid':counts['INVALID'],'incomplete':counts['INCOMPLETE'],'unknown':counts['UNKNOWN'],'unsent':counts['NOT_SENT'],'known_used_tokens':sum(v['tokens'] for v in results)}
    if 'panel_accounting' in reference:check('panel/accounting',accounting,reference['panel_accounting'],'panel64','RECOMPUTED_ALL_PLANNED')
    require(len(results)==4,'exact four configurations required');return results

def replay(data,reference):
    CHECKS.clear();require(data['schema']=='author_derived.full_manuscript.v1','wrong evidence schema');require(set(data['operators'])==OPS,'operator pool changed')
    for label,rows in [('external32',data['external_rows']),('pilot8',data['pilot']['rows']),('known8',data['known8']['rows']),('mitdb22',data['mitdb22']['rows']),('development134',data['ridge']['development_rows'])]:
        c=data['cohorts'][label];ids=sorted(r['id'] for r in rows);require(ids==c['ids'] and len(ids)==c['count'] and hashlib.sha256(canonical(ids)).hexdigest()==c['sha256'],'cohort fingerprint mismatch '+label)
    results={'historical':replay_historical(data,reference),'old8':replay_old8(data,reference),'ridge':replay_ridge(data,reference),'mitdb22':replay_mitdb(data,reference),'panel':replay_panel(data,reference)}
    return {'status':'PASS','numeric_checks':len(CHECKS),'new_API_calls':0,'raw_signal_reads':0,'new_detector_fits':0,'new_selector_fits':0,'numpy_version':np.__version__,'results':results,'checks':list(CHECKS),
        'limits':['Replays author-derived AP/selection artifacts, not raw-signal AP computation or model generation.','Ridge performance is recalculated from saved OOF/external predictions; no refitting or feature/inference reproduction.','Model aliases lacking provider-pinned snapshots retain their original alias uncertainty.','Masked identity proof and frozen historical configuration/payload hashes are metadata attestation, not recoverable prompt contents.','Bootstrap intervals are conditional on selected source/dependence groups; not unseen-source confidence.']}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data-dir',type=Path,default=ROOT/'data/historical');p.add_argument('--output',type=Path,default=ROOT/'reports/replay_full.json');args=p.parse_args()
    report=replay(load(args.data_dir/'evidence.json'),load(args.data_dir/'reference_endpoints.json'))
    report['public_input_sha256']={name:hashlib.sha256((args.data_dir/name).read_bytes()).hexdigest() for name in ['evidence.json','reference_endpoints.json']}
    report['replay_source_sha256']={name:hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest() for name in ['replay_full.py','historical_statistics.py']}
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
    with (args.output.parent/'numeric_claims.csv').open('w',newline='',encoding='utf8') as f:
        writer=csv.DictWriter(f,fieldnames=['metric','status','cohort','method','actual','expected','absolute_tolerance']);writer.writeheader()
        for row in CHECKS:writer.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v for k,v in row.items()})
    print(json.dumps({k:report[k] for k in ['status','numeric_checks','new_API_calls','raw_signal_reads','new_detector_fits','new_selector_fits']}))

if __name__=='__main__':
    try:main()
    except (EvidenceError,ValueError,TypeError,KeyError,OSError) as error:raise SystemExit('REPLAY_FAILED: '+str(error)) from None
