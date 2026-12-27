import numpy as np
import pandas as pd

REQUIRED_COLS = [
    "transaction_id",
    "timestamp",
    "sender_account",
    "receiver_account",
    "amount",
    "channel",
    "city",
    "sender_account_age_days",
]


def validate_and_load(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Отсутствуют обязательные колонки: {', '.join(missing)}")

    out = df.copy()
    out["ts"] = pd.to_datetime(out["timestamp"], errors="coerce")
    out["amount"] = pd.to_numeric(out["amount"], errors="coerce")
    out["sender_account_age_days"] = pd.to_numeric(
        out["sender_account_age_days"], errors="coerce"
    )
    out = out.dropna(subset=["ts", "amount", "sender_account_age_days"])
    if out.empty:
        raise ValueError("После проверки типов не осталось валидных строк.")
    return out


def score_transactions(df: pd.DataFrame) -> pd.DataFrame:
    d = (
        validate_and_load(df)
        .sort_values(["sender_account", "ts", "transaction_id"])
        .reset_index(drop=True)
    )

    sender_med = (
        d.groupby("sender_account")["amount"].transform("median").replace(0, np.nan)
    )
    d["ratio_med"] = (d["amount"] / sender_med).fillna(1.0)

    d["is_night"] = d["ts"].dt.hour.between(0, 5) & (d["amount"] >= 30000)

    prev_ts = d.groupby("sender_account")["ts"].shift(1)
    d["is_burst"] = ((d["ts"] - prev_ts).dt.total_seconds() / 60.0) <= 15

    d["is_young_large"] = (d["sender_account_age_days"] <= 30) & (d["amount"] >= 100000)

    thresholds = [50000, 100000, 250000, 500000, 1000000]
    d["is_near_round"] = d["amount"].apply(
        lambda a: any(0.95 * t <= a < t for t in thresholds)
    )

    # Собственный признак: Fan-in Hub (сбор средств на хаб от >= 4 отправителей)
    fan_in = d.groupby("receiver_account")["sender_account"].nunique()
    d["fan_in_cnt"] = d["receiver_account"].map(fan_in).fillna(0)
    d["is_fan_in_hub"] = (d["fan_in_cnt"] >= 4) & (d["amount"] >= 30000)

    # Транзитный счёт: входящие средства уходят дальше в течение 2 часов
    transit_ids = set()
    by_recv = {k: g for k, g in d.groupby("receiver_account")}
    for acc, g_out in d.groupby("sender_account"):
        g_in = by_recv.get(acc)
        if g_in is None:
            continue
        in_amt = g_in["amount"].values
        for _, row in g_out.iterrows():
            dt = (row["ts"] - g_in["ts"]).dt.total_seconds()
            mask = (dt > 0) & (dt <= 7200)
            if (
                mask.any()
                and row["amount"] >= 20000
                and row["amount"] >= 0.7 * in_amt[mask].sum()
            ):
                transit_ids.add(row["transaction_id"])
    d["is_transit"] = d["transaction_id"].isin(transit_ids)

    score = np.zeros(len(d), dtype=float)
    reasons = [[] for _ in range(len(d))]

    def add_rule(mask, pts, text):
        nonlocal score
        idx = np.where(mask.values)[0]
        score[idx] += pts
        for i in idx:
            reasons[i].append(text)

    add_rule(d["ratio_med"] >= 15, 35, "сумма в 15+ раз выше обычной для счёта")
    add_rule(
        (d["ratio_med"] >= 6) & (d["ratio_med"] < 15),
        20,
        "сумма в 6+ раз выше обычной для счёта",
    )
    add_rule(d["is_transit"], 30, "транзитный перевод в течение 2 часов")
    add_rule(d["is_young_large"], 25, "молодой счёт (<=30 дн.) и крупная сумма")
    add_rule(d["is_burst"], 20, "серия переводов за <=15 минут")
    add_rule(d["is_fan_in_hub"], 20, "свой признак: сбор на хаб (>=4 отправителей)")
    add_rule(d["is_near_round"], 15, "сумма чуть ниже круглого порога")
    add_rule(d["is_night"], 15, "ночная операция (00:00–05:59)")

    d["risk_score"] = np.clip(np.round(score), 0, 100).astype(int)
    d["risk_level"] = pd.cut(
        d["risk_score"],
        bins=[-1, 39, 69, 100],
        labels=["Низкий", "Средний", "Высокий"],
    ).astype(str)
    d["reasons"] = ["; ".join(r[:3]) if r else "аномалий не выявлено" for r in reasons]
    return d.sort_values("transaction_id").reset_index(drop=True)
