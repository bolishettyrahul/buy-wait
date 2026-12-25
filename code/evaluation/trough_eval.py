"""Component eval: forecaster accuracy against back-solved trough targets.

For every non-capped sample the ground-truth trough is recoverable exactly:
    implied_trough = amount_safe_to_pay + minimum_balance_to_keep
This turns end-to-end labels into a direct regression target for the forecaster.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import pandas as pd
import fx
import io_layer, state as S, forecast as F
from extract import cache as EC

def main(use_images=True):
    d = io_layer.load(); rt = fx.FxTable(d.rates)
    evd = EC.evidence_for(d.messages)
    imgs = EC.load_image_amounts() if use_images else None
    rows = []
    for r in d.samples.itertuples():
        p = d.profile(r.user_id)
        st = S.build_state(d, rt, r.user_id, r.request_date, evidence=evd.get(r.user_id), image_amounts=imgs)
        c = F.build_curve(st)
        rows.append(dict(
            rid=r.request_id,
            capped=float(r.amount_safe_to_pay) >= float(r.requested_amount) - 1e-6,
            true=float(r.amount_safe_to_pay),
            pred=round(F.safe_amount_today(st, c, float(r.requested_amount)), 2),
            implied_trough=float(r.amount_safe_to_pay) + float(p.minimum_balance_to_keep),
            pred_trough=round(c.trough(), 2),
            req=float(r.requested_amount)))
    df = pd.DataFrame(rows)
    t = df[~df.capped].copy()
    t['ape'] = (t.pred_trough - t.implied_trough).abs() / t.implied_trough.abs().clip(lower=1)
    df['sape'] = (df.pred - df.true).abs() / df.req
    pd.set_option('display.width', 200)
    print(df.to_string(index=False))
    print(f"\nnon-capped targets: {len(t)}")
    print(f"trough  medAPE={t.ape.median():.4f}  meanAPE={t.ape.mean():.4f}  "
          f"<1%={(t.ape < 0.01).sum()}/{len(t)}  <5%={(t.ape < 0.05).sum()}/{len(t)}")
    print(f"safe    <1% of requested: {(df.sape < 0.01).sum()}/25   medAPE={df.sape.median():.4f}")
    print("\nworst rows:")
    print(t.nlargest(6, 'ape')[['rid', 'implied_trough', 'pred_trough', 'ape']].to_string(index=False))

if __name__ == "__main__":
    import sys
    main(use_images="--no-images" not in sys.argv)
