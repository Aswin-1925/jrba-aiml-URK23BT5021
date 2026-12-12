
import sys
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


def load_raw(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def clean_customers(raw):
    # AI-assisted (ChatGPT), checked by me.
    # Work on a copy so the caller's original DataFrame is unchanged.
    df = raw.copy(deep=True)
    original_columns = df.columns.tolist()

    # R1: Trim leading and trailing spaces from every value.
    for column in df.columns:
        df[column] = df[column].str.strip()

    # R2: Standardize plan and area_type capitalization.
    df["plan"] = df["plan"].str.title()
    df["area_type"] = df["area_type"].str.title()

    # R3: Remove currency text and commas, then convert to integers.
    fee = df["monthly_fee"].str.replace("Rs", "", regex=False)
    fee = fee.str.replace(",", "", regex=False).str.strip()
    df["monthly_fee"] = pd.to_numeric(fee, errors="raise").astype(int)

    # R4: Keep only known Yes/No churn outcomes.
    churn = df["churned"].str.casefold().map({"yes": 1, "no": 0})
    df = df.loc[churn.notna()].copy()
    df["churned"] = churn.loc[df.index].astype(int)

    # R5: Keep the first occurrence of each customer ID.
    df = df.drop_duplicates(subset="customer_id", keep="first").copy()

    # R6: Keep valid whole-number tenure values of at least one month.
    tenure = pd.to_numeric(df["tenure_months"], errors="coerce")
    valid_tenure = tenure.notna() & (tenure >= 1) & (tenure % 1 == 0)
    df = df.loc[valid_tenure].copy()
    df["tenure_months"] = tenure.loc[df.index].astype(int)

    # R7: Convert speed to numeric; missing values remain NaN.
    df["avg_speed_mbps"] = pd.to_numeric(
        df["avg_speed_mbps"].replace("", pd.NA),
        errors="coerce"
    )

    # R8: Convert the three count columns to integers.
    count_columns = [
        "outages_last_3m",
        "support_calls_last_3m",
        "late_payments_last_6m",
    ]
    for column in count_columns:
        df[column] = pd.to_numeric(df[column], errors="raise").astype(int)

    return df[original_columns].reset_index(drop=True)


def churn_rate_by(df, column):
    rates = df.groupby(column, sort=True)["churned"].mean() * 100
    return rates.round(1)


def main(argv=None):
    if argv is None:
        argv = sys.argv[1:]

    path = argv[0] if argv else "data/customers.csv"

    raw = load_raw(path)
    clean = clean_customers(raw)

    churn_rate = clean["churned"].mean() * 100
    missing_speed = clean["avg_speed_mbps"].isna().sum()

    print(f"Raw rows: {len(raw)}")
    print(f"Clean rows: {len(clean)}")
    print(f"Churn rate: {churn_rate:.1f}%")
    print(f"Missing avg_speed_mbps: {missing_speed}")

    output_dir = Path("out")
    output_dir.mkdir(parents=True, exist_ok=True)

    clean.to_csv(output_dir / "customers_clean.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    payment_rates = churn_rate_by(clean, "payment_mode")
    payment_rates.plot(kind="bar", ax=axes[0])
    axes[0].set_title("Churn Rate by Payment Mode")
    axes[0].set_xlabel("Payment Mode")
    axes[0].set_ylabel("Churn Rate (%)")
    axes[0].tick_params(axis="x", rotation=0)

    support_rates = churn_rate_by(clean, "support_calls_last_3m")
    support_rates.plot(kind="bar", ax=axes[1])
    axes[1].set_title("Churn Rate by Support Calls")
    axes[1].set_xlabel("Support Calls in Last 3 Months")
    axes[1].set_ylabel("Churn Rate (%)")
    axes[1].tick_params(axis="x", rotation=0)

    # Additional EDA chart: churn rate by subscription plan.
    plan_rates = churn_rate_by(clean, "plan")

    fig, ax = plt.subplots(figsize=(7, 5))
    plan_rates.plot(kind="bar", ax=ax)
    ax.set_title("Churn Rate by Plan")
    ax.set_xlabel("Plan")
    ax.set_ylabel("Churn Rate (%)")
    ax.tick_params(axis="x", rotation=0)

    fig.tight_layout()
    fig.savefig(output_dir / "churn_by_plan.png", dpi=150)
    plt.close(fig)
    
    fig.tight_layout()
    fig.savefig(output_dir / "eda.png", dpi=150)
    plt.close(fig)

    return 0


if __name__ == "__main__":
    sys.exit(main())