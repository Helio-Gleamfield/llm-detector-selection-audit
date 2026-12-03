"""Offline consistency check of the new R/M/N table against the frozen evidence."""
import json
from collections import Counter
from pathlib import Path
from statistics import mean
ROOT = Path(__file__).resolve().parents[1]
evidence = json.loads((ROOT/'data/historical/evidence.json').read_text(encoding='utf-8'))
cohort = {r['id']: r for r in evidence['external_rows']}
slots = evidence['historical']['deepseek-flash']['slots']
expected = {
    'R': (0.78125, 0.0625, 0.16885634332061128),
    'M': (0.53125, 0.1875, 0.18840353747957214),
    'N': (0.609375, 0.125, 0.19647037777476403),
}
for arm, (exp_r, exp_m, exp_ap) in expected.items():
    observed = [s for s in slots if s['arm'] == arm]
    assert len(observed) == 64, (arm, len(observed))
    assert all(s['status'] == 'VALID' for s in observed), arm
    val = [cohort[s['id']]['ap'][s['choice']] for s in observed if cohort[s['id']]['AP_defined']]
    assert len(val) == 44
    q_r = mean(s['choice'] == 'robust_global' for s in observed)
    q_m = mean(s['choice'] == 'rolling_mad' for s in observed)
    ap = mean(val)
    assert abs(q_r-exp_r)<1e-12 and abs(q_m-exp_m)<1e-12 and abs(ap-exp_ap)<1e-12
    print(f'{arm}: robust={100*q_r:.4f}% MAD={100*q_m:.4f}% AP(22)={ap:.10f}')
print('PASS: manuscript example-arm table matches frozen 32/22 data')
