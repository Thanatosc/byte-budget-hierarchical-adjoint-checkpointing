"""Derived tables; retain failures and mark qualified performance separately."""
from common import OUT,save
import csv,json,statistics


def write_csv(name,rows):
    if not rows:return
    with (OUT/'results'/name).open('x',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def summary(arm,rows,expected):
    assert len(rows)==expected,(arm,len(rows),expected)
    assert len({r['tag'] for r in rows})==expected
    fields=[];policies=[];pairs=[];cells=[];cache_pairs=[];cache_cells=[]
    for r in rows:
        for s in r['results']:
            fields.append(dict(arm=arm,case_id=r['case_id'],policy=r['policy'],block=r['block'],
                shot_index=s['index'],seconds=s['elapsed_seconds'],budget_bytes=r['budget_bytes'],
                gradient_error=s.get('relative_gradient_error'),quality_valid=s.get('quality_valid',False),
                budget_valid=s.get('budget_valid',False),peak_bytes=s['peak_checkpoint_bytes'],
                replay_steps=s['replay_steps'],encodes=s['encodes'],decodes=s['decodes'],
                codec_seconds=s['compress_seconds']+s['decompress_seconds'],
                fallback_rejects=s.get('fallback_rejects',0),shot_restarts=s['shot_restarts'],
                completed=s['completed'],source='logs/'+r['tag']+'.json'))
    for case in sorted({r['case_id'] for r in rows}):
        case_rows=[r for r in rows if r['case_id']==case]
        selected=json.loads((OUT/'results'/f'{case}_selection_v2.json').read_text(encoding='utf-8'))
        if arm=='primary':
            block_rows=[]
            for block in range(5):
                cached=next(r for r in case_rows if r['block']==block and r['policy']=='hrevolve_cached')
                uncached=next(r for r in case_rows if r['block']==block and r['policy']=='hrevolve_uncached')
                assert cached['slots']==uncached['slots']
                row=dict(case_id=case,block=block,slots=cached['slots'],
                    cached_seconds=cached['total_solve_seconds'],uncached_seconds=uncached['total_solve_seconds'],
                    saving_percent=100*(1-cached['total_solve_seconds']/uncached['total_solve_seconds']),
                    qualified=cached['quality_valid'] and uncached['quality_valid'] and
                        all(s.get('budget_valid',False) for r in (cached,uncached) for s in r['results']))
                block_rows.append(row);cache_pairs.append(row)
            qualified=[r for r in block_rows if r['qualified']]
            cache_cells.append(dict(case_id=case,slots=cached['slots'],cache_effect_identifiable=cached['slots']>0,
                raw_median_saving_percent=statistics.median(r['saving_percent'] for r in block_rows),
                qualified_pairs=len(qualified),qualified_median_saving_percent=statistics.median(r['saving_percent'] for r in qualified) if qualified else None))
        for policy in sorted({r['policy'] for r in case_rows}):
            own=[r for r in case_rows if r['policy']==policy]
            assert len(own)==5
            times=[r['total_solve_seconds'] for r in own]
            checks=[s for r in own for s in r['results']]
            valid=[r['total_solve_seconds'] for r in own if r['quality_valid'] and all(s.get('budget_valid',False) for s in r['results'])]
            policies.append(dict(arm=arm,case_id=case,policy=policy,slots=own[0]['slots'],
                raw_median_seconds=statistics.median(times),raw_min_seconds=min(times),raw_max_seconds=max(times),
                sample_cv_percent=100*statistics.stdev(times)/statistics.mean(times),
                quality_passes=sum(s.get('quality_valid',False) for s in checks),field_checks=len(checks),
                maximum_gradient_error=max(s.get('relative_gradient_error',0) for s in checks),
                valid_worker_count=len(valid),valid_median_seconds=statistics.median(valid) if valid else None,
                median_replay_steps=statistics.median(s['replay_steps'] for s in checks),
                median_encodes=statistics.median(s['encodes'] for s in checks),
                median_decodes=statistics.median(s['decodes'] for s in checks),
                median_codec_seconds=statistics.median(s['compress_seconds']+s['decompress_seconds'] for s in checks),
                peak_bytes=max(s['peak_checkpoint_bytes'] for s in checks),budget_bytes=own[0]['budget_bytes'],
                fallback_rejects=sum(s.get('fallback_rejects',0) for s in checks),
                shot_restarts=sum(s['shot_restarts'] for s in checks),
                profile_seconds=own[0]['profile_seconds'],
                median_planning_seconds=statistics.median(r['planning_seconds'] for r in own),
                empirical_search_solve_seconds=selected['empirical_search_solve_seconds'],
                empirical_search_wall_seconds=selected['empirical_search_wall_seconds'],
                light_selection_seconds=selected['light_selection_seconds']))
        for comparator in ('hrevolve_cached','hrevolve_cached_light','retained_byte_work','hrevolve_uncached'):
            if comparator not in {r['policy'] for r in case_rows}:continue
            both=[]
            for block in range(5):
                method=next(r for r in case_rows if r['block']==block and r['policy']=='byte_hrevolve_cost')
                base=next(r for r in case_rows if r['block']==block and r['policy']==comparator)
                qualified=method['quality_valid'] and base['quality_valid'] and all(s.get('budget_valid',False) for r in (method,base) for s in r['results'])
                row=dict(arm=arm,case_id=case,block=block,method='byte_hrevolve_cost',baseline=comparator,
                    method_seconds=method['total_solve_seconds'],baseline_seconds=base['total_solve_seconds'],
                    saving_percent=100*(1-method['total_solve_seconds']/base['total_solve_seconds']),
                    method_quality_valid=method['quality_valid'],baseline_quality_valid=base['quality_valid'],qualified=qualified)
                pairs.append(row);both.append(row)
            good=[r for r in both if r['qualified']]
            cells.append(dict(arm=arm,case_id=case,baseline=comparator,
                raw_median_saving_percent=statistics.median(r['saving_percent'] for r in both),
                raw_wins=sum(r['saving_percent']>0 for r in both),qualified_pairs=len(good),
                qualified_median_saving_percent=statistics.median(r['saving_percent'] for r in good) if good else None,
                qualified_wins=sum(r['saving_percent']>0 for r in good)))
    write_csv(f'{arm}_field_checks_v2.csv',fields)
    write_csv(f'{arm}_policy_summary_v2.csv',policies)
    write_csv(f'{arm}_raw_pairs_v2.csv',pairs)
    write_csv(f'{arm}_cost1_cells_v2.csv',cells)
    write_csv(f'{arm}_cache_pairs_v2.csv',cache_pairs)
    record=dict(arm=arm,workers=len(rows),field_checks=len(fields),
        quality_passes=sum(r['quality_valid'] for r in fields),budget_passes=sum(r['budget_valid'] for r in fields),
        cost1_checks=sum(r['policy']=='byte_hrevolve_cost' for r in fields),
        cost1_quality_passes=sum(r['policy']=='byte_hrevolve_cost' and r['quality_valid'] for r in fields),
        failures=[r for r in fields if not r['quality_valid'] or not r['budget_valid']],cost1_cells=cells,cache_cells=cache_cells,
        inference_limit='Five interleaved blocks; incomplete counterbalancing and nonstationary timing. Descriptive paired medians, no IID significance claim.',
        saving_definition='100*(1-method_time/baseline_time); per-block paired; failed pairs diagnostic only')
    save(f'results/{arm}_analysis_v2.json',record)
    print(json.dumps({k:v for k,v in record.items() if k not in ('failures','cost1_cells','cache_cells')},ensure_ascii=False),flush=True)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('arm',choices=['primary','accuracy']);args=p.parse_args()
    rows=[]
    for path in (OUT/'logs').glob('*_v2.json'):
        row=json.loads(path.read_text(encoding='utf-8'))
        if row.get('action')=='solve' and (('_e1e5' in row['data_id'])==(args.arm=='accuracy')):rows.append(row)
    summary(args.arm,rows,455 if args.arm=='primary' else 195)
