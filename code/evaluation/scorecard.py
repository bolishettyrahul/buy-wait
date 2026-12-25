"""Standalone scorecard for Buy or Wait? — mirrors the shared metric template.

    python code/evaluation/scorecard.py          # run from repo root

Reads only CSVs, imports nothing from code/, so it runs on any checkout.
Labelled metrics come from the 25 samples; safety/invariant metrics run on all 250.
"""
from __future__ import annotations
import csv, difflib, re, sys, collections
from pathlib import Path
from datetime import date

ROOT = Path(__file__).resolve().parents[2] if "evaluation" in str(Path(__file__)) else Path.cwd()

def rows(p):  return list(csv.DictReader(open(p, encoding="utf-8")))
def d(s):     y,m,dd = map(int, s.split("-")); return date(y,m,dd)
def f(x):     return float(x) if str(x).strip() not in ("","nan") else 0.0

COLUMNS = ["request_id","amount_safe_to_pay","affordability_status","recommended_payment_method",
           "payment_plan","earliest_date_for_full_payment","spending_changes_needed","decision_explanation"]
STATUSES = {"affordable_now","affordable_with_plan","affordable_later","not_affordable"}
METHODS  = {"full_payment","partial_payment","installments","wait","not_recommended"}

def macro_f1(truth, pred):
    labels = sorted(set(truth) | set(pred)); f1s = []
    for L in labels:
        tp = sum(1 for t,p in zip(truth,pred) if p==L and t==L)
        fp = sum(1 for t,p in zip(truth,pred) if p==L and t!=L)
        fn = sum(1 for t,p in zip(truth,pred) if p!=L and t==L)
        pr = tp/(tp+fp) if tp+fp else 0.0
        rc = tp/(tp+fn) if tp+fn else 0.0
        f1s.append(2*pr*rc/(pr+rc) if pr+rc else 0.0)
    return sum(f1s)/len(f1s)

def norm_plan(x):
    x = (x or "").strip()
    if x in ("none",""): return "none"
    try:
        return "|".join(s.split(":")[0]+":"+f"{float(s.split(':')[1]):.2f}" for s in x.split("|"))
    except Exception:
        return x

# ---------------------------------------------------------------- accuracy
gt   = {r["request_id"]: r for r in rows(ROOT/"dataset/sample_requests.csv")}
pred = {r["request_id"]: r for r in rows(ROOT/"output_samples.csv")}
ids  = [i for i in gt if i in pred]; n = len(ids)

ts = [gt[i]["affordability_status"] for i in ids];        ps = [pred[i]["affordability_status"] for i in ids]
tm = [gt[i]["recommended_payment_method"] for i in ids];  pm = [pred[i]["recommended_payment_method"] for i in ids]

status_acc = sum(a==b for a,b in zip(ts,ps))/n
method_acc = sum(a==b for a,b in zip(tm,pm))/n
date_exact = sum((gt[i]["earliest_date_for_full_payment"] or "").strip()
                 ==(pred[i]["earliest_date_for_full_payment"] or "").strip() for i in ids)/n
plan_raw   = sum((gt[i]["payment_plan"] or "").strip()==(pred[i]["payment_plan"] or "").strip() for i in ids)/n
plan_norm  = sum(norm_plan(gt[i]["payment_plan"])==norm_plan(pred[i]["payment_plan"]) for i in ids)/n
chg_exact  = sum((gt[i]["spending_changes_needed"] or "").strip()
                 ==(pred[i]["spending_changes_needed"] or "").strip() for i in ids)/n
exp_exact  = sum(gt[i]["decision_explanation"].strip()==pred[i]["decision_explanation"].strip() for i in ids)/n
exp_sim    = sum(difflib.SequenceMatcher(None, pred[i]["decision_explanation"].strip(),
                                         gt[i]["decision_explanation"].strip()).ratio() for i in ids)/n

def amt_band(tol, denom):
    hit = 0
    for i in ids:
        a, b = f(pred[i]["amount_safe_to_pay"]), f(gt[i]["amount_safe_to_pay"])
        base = b if denom=="truth" else f(gt[i]["requested_amount"])
        if base <= 0: hit += (abs(a-b) <= 0.51)
        elif abs(a-b)/base <= tol: hit += 1
    return hit/n

rel = sorted(abs(f(pred[i]["amount_safe_to_pay"])-f(gt[i]["amount_safe_to_pay"]))/max(f(gt[i]["amount_safe_to_pay"]),1e-9)
             for i in ids)

# ---------------------------------------------- safety / invariant gate (250)
full = rows(ROOT/"output.csv"); reqs = {r["request_id"]: r for r in rows(ROOT/"dataset/requests.csv")}
opts = collections.defaultdict(list)
for o in rows(ROOT/"dataset/request_payment_options.csv"): opts[o["request_id"]].append(o)

V = []
def v(rid, rule): V.append(f"[{rid}] {rule}")
if [c.strip() for c in full[0].keys()] != COLUMNS: v("<file>", "column order/name mismatch")
if len(full) != len(reqs):                         v("<file>", f"row count {len(full)} != {len(reqs)}")
if len({r['request_id'] for r in full}) != len(full): v("<file>", "duplicate request_id")

for r in full:
    rid = r["request_id"]; q = reqs.get(rid)
    if q is None: v(rid, "unknown request_id"); continue
    amt, req = f(r["amount_safe_to_pay"]), f(q["requested_amount"])
    if not (-0.005 <= amt <= req + 0.51):          v(rid, "bounds 0<=amount<=requested")
    if r["affordability_status"] not in STATUSES:  v(rid, "illegal affordability_status")
    if r["recommended_payment_method"] not in METHODS: v(rid, "illegal recommended_payment_method")
    if not r["decision_explanation"].strip():      v(rid, "empty decision_explanation")
    plan = (r["payment_plan"] or "").strip()
    if plan != "none":
        segs = plan.split("|")
        if any(not re.fullmatch(r"\d{4}-\d{2}-\d{2}:\d+(\.\d+)?", s) for s in segs): v(rid, "malformed payment_plan segment")
        else:
            ds = [s.split(":")[0] for s in segs]
            if ds != sorted(ds):                        v(rid, "payment_plan not chronological")
            if max(ds) > q["desired_completion_date"]:  v(rid, "plan finishes after desired_completion_date")
    if r["affordability_status"] == "affordable_now" and r["earliest_date_for_full_payment"] != q["request_date"]:
        v(rid, "affordable_now but earliest_date != request_date")
    if r["recommended_payment_method"] == "partial_payment":
        if r["affordability_status"] != "affordable_with_plan": v(rid, "partial_payment without affordable_with_plan")
        segs = plan.split("|")
        if len(segs) != 2:                                      v(rid, "partial_payment plan != 2 payments")
        elif abs(sum(float(s.split(":")[1]) for s in segs) - req) > 0.51: v(rid, "partial payments do not sum to requested")
    if r["recommended_payment_method"] == "installments":
        ok = False
        for o in opts[rid]:
            if o["payment_method"] != "installments": continue
            nn = int(float(o["number_of_payments"])); fq = int(float(o["payment_frequency_days"] or 0))
            st = d(o["first_payment_date"]); pa = float(o["payment_amount"])
            from datetime import timedelta
            exp = [((st+timedelta(days=fq*k)).isoformat(), pa) for k in range(nn)]
            got = [(s.split(":")[0], float(s.split(":")[1])) for s in plan.split("|")]
            if len(exp)==len(got) and all(x[0]==y[0] and abs(x[1]-y[1])<0.51 for x,y in zip(exp,got)): ok=True; break
        if not ok: v(rid, "installment plan matches no supplied payment_option")
    if r["spending_changes_needed"].strip() not in ("none",""):
        parts = r["spending_changes_needed"].split("|")
        if len(parts) > 3: v(rid, ">3 spending changes")
        eids = [p.split(":")[1] for p in parts if len(p.split(":")) > 1]
        if len(set(eids)) != len(eids): v(rid, "stop and reduce_to on the same event")

# ------------------------------------------------------------------- report
W = 46
def line(k, val, extra=""): print(f"{k:<34}{val:>10}  {extra}")
print("="*76); print(f"  SCORECARD   labelled n={n}   full set n={len(full)}"); print("="*76)
line("Status accuracy",              f"{status_acc*100:.0f}%",  f"{round(status_acc*n)}/{n}")
line("Status Macro F1",              f"{macro_f1(ts,ps):.4f}")
line("Method accuracy",              f"{method_acc*100:.0f}%",  f"{round(method_acc*n)}/{n}")
line("Method Macro F1",              f"{macro_f1(tm,pm):.4f}")
line("Earliest date exact",          f"{date_exact*100:.0f}%",  f"{round(date_exact*n)}/{n}")
line("Payment plan exact (raw)",     f"{plan_raw*100:.0f}%",    f"{round(plan_raw*n)}/{n}")
line("Payment plan exact (2dp norm)",f"{plan_norm*100:.0f}%",   f"{round(plan_norm*n)}/{n}")
line("Spending changes exact",       f"{chg_exact*100:.0f}%",   f"{round(chg_exact*n)}/{n}")
print("-"*76)
line("Amount within 1% (of truth)",  f"{amt_band(.01,'truth')*100:.0f}%",  f"{round(amt_band(.01,'truth')*n)}/{n}")
line("Amount within 5% (of truth)",  f"{amt_band(.05,'truth')*100:.0f}%",  f"{round(amt_band(.05,'truth')*n)}/{n}")
line("Amount within 1% (of requested)", f"{amt_band(.01,'req')*100:.0f}%", "<- flattering denominator")
line("Amount within 5% (of requested)", f"{amt_band(.05,'req')*100:.0f}%", "<- flattering denominator")
line("Amount median rel. error",     f"{rel[n//2]*100:.2f}%")
print("-"*76)
line("Explanation exact",            f"{exp_exact*100:.0f}%",   f"{round(exp_exact*n)}/{n}")
line("Explanation similarity",       f"{exp_sim:.4f}")
print("-"*76)
line("Safety violations (250 rows)", f"{len(V)}")
for x in V[:15]: print("   ", x)
print("="*76)
