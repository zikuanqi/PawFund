"""Transparent, editable unit-economics assumptions for the demo writeup.

These are planning scenarios, not forecasts.  The synthetic GiveWise pilot is
NOT used to set the funds-raised column, because it was not estimated on real
recipients; we deliberately use a simpler, conservative scenario model instead.
"""

from __future__ import annotations

import json

import pandas as pd

from pawfund.paths import REPORTS


def row(name, hosting, inference, storage, conv, gift, attach, active=1000):
    gifts = active * conv
    gift_rm = gifts * gift
    plus = active * attach
    plus_rm = plus * 12
    raised = gift_rm + plus_rm
    cost = hosting + inference * active / 1000 + storage
    return {
        "scenario": name, "active_users_month": active, "hosting_rm_month": hosting,
        "inference_rm_per_1000_users": inference, "storage_etc_rm_month": storage,
        "total_cost_rm_month": round(cost, 2), "gift_conversion_pct": conv * 100,
        "avg_gift_rm": gift, "premium_attach_pct": attach * 100, "premium_price_rm": 12,
        "gift_funds_rm": round(gift_rm, 2), "premium_funds_rm": round(plus_rm, 2),
        "expected_funds_rm": round(raised, 2),
        "cost_as_pct_of_funds": round(cost / raised * 100, 2) if raised else None,
        "break_even_active_users": round(cost / (conv * gift + attach * 12), 1) if (conv * gift + attach * 12) > 0 else None,
    }


def main():
    REPORTS.mkdir(exist_ok=True, parents=True)
    rows = [
        row("low", hosting=32, inference=0.10, storage=0.5, conv=0.010, gift=20, attach=0.004),
        row("base", hosting=25, inference=0.06, storage=0.3, conv=0.040, gift=31.2, attach=0.015),
        row("high", hosting=28, inference=0.08, storage=0.4, conv=0.060, gift=38, attach=0.030),
    ]
    df = pd.DataFrame(rows)
    df.to_csv(REPORTS / "unit_economics.csv", index=False)
    (REPORTS / "unit_economics.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    # Sensitivity for the base per-user economics at different audience sizes.
    sens = []
    for active in (100, 1000, 10000):
        # one small instance covers the demo tier; allow hosting to scale at 10k.
        hosting = 25 if active <= 1000 else 60
        sens.append(row("base_sensitivity", hosting=hosting, inference=0.06, storage=0.3,
                        conv=0.040, gift=31.2, attach=0.015, active=active))
    pd.DataFrame(sens).to_csv(REPORTS / "unit_economics_sensitivity.csv", index=False)
    print(df[["scenario", "total_cost_rm_month", "expected_funds_rm", "cost_as_pct_of_funds", "break_even_active_users"]].to_string(index=False))
    print("base sensitivity:")
    print(pd.DataFrame(sens)[["active_users_month", "total_cost_rm_month", "expected_funds_rm", "cost_as_pct_of_funds"]].to_string(index=False))


if __name__ == "__main__":
    main()
