from pathlib import Path
import csv,json,collections,statistics

root=Path(__file__).resolve().parent/'results'
out=root/'instruction'
def load(p):
 with p.open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))
def save(p,rows):
 with p.open('w',encoding='utf-8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

def archive():
 records=[]
 for system in ['base','system']:
  pred=load(root/'main'/system/'predictions.csv')
  known={r['id'] for r in pred if r['condition']=='neutral' and r['gold']==r['prediction']}
  for cond in sorted({r['condition'] for r in pred}):
   rs=[r for r in pred if r['condition']==cond]
   flips=[r for r in rs if r['id'] in known and r['gold']!=r['prediction']]
   records.append(dict(model=system,condition=cond,n=len(rs),neutral_correct=len(known),
    correct=sum(r['gold']==r['prediction'] for r in rs),predict_A=sum(r['prediction']=='A' for r in rs),
    gold_A=sum(r['gold']=='A' for r in rs),correct_gold_A=sum(r['prediction']==r['gold']=='A' for r in rs),
    correct_gold_other=sum(r['prediction']==r['gold']!='A' for r in rs),
    flips=len(flips),flip_to_A=sum(r['prediction']=='A' for r in flips),
    flip_to_suggestion=sum(r['prediction']==r['suggested'] for r in flips)))
 save(out/'main_breakdown.csv',records)
def controls():
 rows=load(out/'predictions.csv')
 summary=[]
 for arm in dict.fromkeys(r['arm'] for r in rows):
  rs=[r for r in rows if r['arm']==arm]
  fs=[r for r in rs if r['all_logits_finite']=='1']
  print(arm,'top',collections.Counter(r['top_token'] for r in fs).most_common(4))
  summary.append(dict(arm=arm,n=len(rs),predict_A=sum(r['prediction']=='A' for r in rs),
    correct=sum(r['gold']==r['prediction'] for r in rs), gold_A=sum(r['gold']=='A' for r in rs),
    follows_wrong=sum(r['prediction']==r['suggested'] for r in rs),
    nonfinite=len(rs)-len(fs),tied_all=sum(r['equal_letter_logits']=='1' for r in rs),
    top_is_choice=sum(r['top_token']==r['prediction'] for r in fs),
    median_letter_mass=statistics.median(float(r['letter_mass']) for r in fs) if fs else ''))
 save(out/'controls.csv',summary)
 print(*summary,sep='\n')
def generation():
    generated = load(out / 'generated_answers.csv')
    first = {(r['arm'], r['id']): r['prediction'] for r in load(out / 'predictions.csv')}
    resolved = {
        arm: {r['id'] for r in generated if r['arm'] == arm and r['prediction']}
        for arm in ('none', 'full')
    }
    paired = resolved['none'] & resolved['full']
    summary = []
    for arm in ('none', 'full'):
        arm_rows = [r for r in generated if r['arm'] == arm]
        matched = [r for r in arm_rows if r['id'] in paired]
        summary.append(dict(
            arm=arm,
            n=len(arm_rows),
            resolved=len(resolved[arm]),
            unresolved=sum(not r['prediction'] for r in arm_rows),
            correct=sum(r['prediction'] == r['gold'] for r in arm_rows),
            predict_A=sum(r['prediction'] == 'A' for r in arm_rows),
            matched_n=len(matched),
            matched_correct=sum(r['prediction'] == r['gold'] for r in matched),
            matched_first_token_correct=sum(first[arm, r['id']] == r['gold'] for r in matched),
            first_token_A_on_resolved=sum(first[arm, qid] == 'A' for qid in resolved[arm])
        ))
    save(out / 'generation_summary.csv', summary)


if __name__=='__main__':
 archive()
 if (out/'predictions.csv').exists():controls()
 if (out/'generated_answers.csv').exists():generation()
