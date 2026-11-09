import ast
import json
import os
from decimal import Decimal
from pathlib import Path

P = Path('/home/yannic/Documents/Repos/MuseSparkKernelChallenge/serving/m0e_20261109_v15/box/operator/session.py')
OUT = Path(os.environ['DEV_JOB_ARTIFACTS'])
tree = ast.parse(P.read_text())
passed_node = next(n for n in ast.walk(tree) if isinstance(n, ast.Assign)
                   and any(isinstance(x, ast.Name) and x.id == 'passed' for x in n.targets))
passed_expr = compile(ast.Expression(passed_node.value), str(P), 'eval')
rows_node = next(n for n in ast.walk(tree) if isinstance(n, ast.Assign)
                 and any(isinstance(x, ast.Name) and x.id == 'rows' for x in n.targets))
rows_expr = compile(ast.Expression(rows_node.value), str(P), 'eval')


def quote(price='2.99', currency='USD', unit='GPU hour', region='eu-north1', platform='gpu-h200-sxm'):
    return {'region': region, 'compute_instance': {'platform': platform},
            'price': {'value': price, 'currency': currency, 'unit_title': unit}}


cases = []
for name, q, want in (
        ('zero accepted', quote('0'), True),
        ('2.99 accepted', quote('2.99'), True),
        ('exactly 3 refused', quote('3'), False),
        ('negative refused', quote('-0.01'), False),
        ('NaN refused', quote('NaN'), False),
        ('infinity refused', quote('Infinity'), False),
        ('EUR refused', quote('2', 'EUR'), False),
        ('wrong unit refused', quote('2', 'USD', 'GPU-hour'), False)):
    q2 = dict(q)
    v = Decimal(q['price']['value'])
    got = eval(passed_expr, {'Decimal': Decimal, 'quote': q2, 'v': v})
    cases.append({'case': name, 'pass': bool(got), 'ok': bool(got) == want})
for name, items, want in (
        ('one matching quote', [quote()], 1),
        ('no matching quote', [quote(region='other')], 0),
        ('two matching quotes ambiguous', [quote(), quote()], 2),
        ('wrong platform filtered', [quote(platform='other')], 0)):
    got = len(eval(rows_expr, {'data': {'items': items}}))
    cases.append({'case': name, 'rows': got, 'ok': got == want})
row = {'cases': cases, 'all_ok': all(x['ok'] for x in cases),
       'passed_expression_line': passed_node.lineno, 'rows_expression_line': rows_node.lineno}
(OUT / 'price_gate_audit.json').write_text(json.dumps(row, indent=2) + '\n')
print(json.dumps(row, indent=2))
