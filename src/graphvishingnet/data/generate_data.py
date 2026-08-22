"""
Synthetic Data Generator for GraphVishingNet

Generates realistic telecom event records with:
- Subscribers, phone numbers, devices, IP addresses, URLs, calls
- Legitimate users with normal calling patterns
- Phishing campaigns with coordinated patterns (shared devices/IPs/URLs)

All generation is seeded for reproducibility. No real data is used.

Usage:
    python -m src.graphvishingnet.data.generate_data [--output-dir data/raw] [--seed 42]
"""

import argparse
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
from faker import Faker

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

NUM_SUBSCRIBERS = 2000
NUM_DEVICES = 1500
NUM_IPS = 800
NUM_URLS = 300
NUM_SIMULATION_DAYS = 30

# Phishing campaign parameters
NUM_PHISHING_CAMPAIGNS = 15
PHONES_PER_CAMPAIGN = (8, 25)
CALLS_PER_CAMPAIGN_PHONE = (50, 200)
SHARED_DEVICES_PER_CAMPAIGN = (2, 6)
SHARED_IPS_PER_CAMPAIGN = (1, 4)
SHARED_URLS_PER_CAMPAIGN = (1, 3)

DEFAULT_OUTPUT_DIR = "data/raw"


def generate_data(output_dir: str = DEFAULT_OUTPUT_DIR, seed: int = 42) -> dict[str, pd.DataFrame]:
    """
    Generate the complete synthetic dataset.

    Returns a dict of DataFrames keyed by entity type.
    Side effect: writes CSV and Parquet files to output_dir.
    """
    rng = np.random.default_rng(seed)
    random.seed(seed)
    Faker.seed(seed)
    fake = Faker()

    print(f"[generate_data] seed={seed}")

    # ---- Subscribers ----
    print(f"[generate_data] Generating {NUM_SUBSCRIBERS} subscribers...")
    subscribers = pd.DataFrame({
        "subscriber_id": [f"SUB-{i:05d}" for i in range(NUM_SUBSCRIBERS)],
        "name": [fake.name() for _ in range(NUM_SUBSCRIBERS)],
        "age": rng.integers(18, 80, size=NUM_SUBSCRIBERS),
        "account_age_months": rng.integers(1, 120, size=NUM_SUBSCRIBERS),
        "is_phishing": False,
    })

    # ---- Phones ----
    phones_per_sub = rng.integers(1, 4, size=NUM_SUBSCRIBERS)
    phones = []
    phone_idx = 0
    for i, (_, sub) in enumerate(subscribers.iterrows()):
        for j in range(phones_per_sub[i]):
            msisdn = f"+1{fake.msisdn()[-10:]}"
            phones.append({
                "phone_id": f"PHN-{phone_idx:06d}",
                "msisdn": msisdn,
                "subscriber_id": sub["subscriber_id"],
                "is_phishing": False,
            })
            phone_idx += 1
    phones_df = pd.DataFrame(phones)
    n_phones = len(phones_df)
    print(f"[generate_data] Generated {n_phones} phone numbers")

    # ---- Devices ----
    devices_df = pd.DataFrame({
        "device_id": [f"DEV-{i:05d}" for i in range(NUM_DEVICES)],
        "imei": ["".join([str(c) for c in rng.integers(0, 10, 15)]) for _ in range(NUM_DEVICES)],
        "model": rng.choice(
            ["iPhone 14", "Samsung S23", "Pixel 7", "OnePlus 11", "Xiaomi 13"],
            size=NUM_DEVICES,
        ),
        "is_phishing": False,
    })

    # ---- IPs ----
    ips_df = pd.DataFrame({
        "ip_id": [f"IP-{i:05d}" for i in range(NUM_IPS)],
        "address": [fake.ipv4_public() for _ in range(NUM_IPS)],
        "is_vpn": rng.random(NUM_IPS) < 0.1,
        "is_phishing": False,
    })

    # ---- URLs ----
    domains = [fake.domain_name() for _ in range(NUM_URLS)]
    urls_df = pd.DataFrame({
        "url_id": [f"URL-{i:05d}" for i in range(NUM_URLS)],
        "url": [f"https://{d}/{fake.uri_path()}" for d in domains],
        "domain": domains,
        "is_phishing": False,
    })

    print(f"[generate_data] Generated {NUM_DEVICES} devices, {NUM_IPS} IPs, {NUM_URLS} URLs")

    # ---- Legitimate entity assignments (vectorized) ----
    # Each phone gets 1-2 devices, 1 IP, 0-5 URLs
    pd_links, pi_links, pu_links = [], [], []
    for idx in range(n_phones):
        pid = phones_df.iloc[idx]["phone_id"]
        n_devs = int(rng.integers(1, 3))
        for di in rng.choice(NUM_DEVICES, size=n_devs, replace=False):
            pd_links.append({"phone_id": pid, "device_id": devices_df.iloc[di]["device_id"]})
        pi_links.append({"phone_id": pid, "ip_id": ips_df.iloc[rng.integers(0, NUM_IPS)]["ip_id"]})
        n_urls = int(rng.integers(0, 6))
        if n_urls > 0:
            for ui in rng.choice(NUM_URLS, size=n_urls, replace=False):
                pu_links.append({"phone_id": pid, "url_id": urls_df.iloc[ui]["url_id"]})

    print(f"[generate_data] Generated entity assignments")

    # ---- Phishing campaigns ----
    print(f"[generate_data] Creating {NUM_PHISHING_CAMPAIGNS} phishing campaigns...")
    campaign_calls = []
    camp_pd_links, camp_pi_links, camp_pu_links = [], [], []

    for camp_idx in range(NUM_PHISHING_CAMPAIGNS):
        num_phones = int(rng.integers(*PHONES_PER_CAMPAIGN))
        camp_phone_idx = rng.choice(n_phones, size=num_phones, replace=False)
        camp_phone_ids = phones_df.iloc[camp_phone_idx]["phone_id"].tolist()

        # Mark as phishing
        phones_df.loc[camp_phone_idx, "is_phishing"] = True
        sub_ids = phones_df.iloc[camp_phone_idx]["subscriber_id"].tolist()
        subscribers.loc[subscribers["subscriber_id"].isin(sub_ids), "is_phishing"] = True

        # Shared devices
        n_sd = int(rng.integers(*SHARED_DEVICES_PER_CAMPAIGN))
        sd_idx = rng.choice(NUM_DEVICES, size=n_sd, replace=False)
        devices_df.loc[sd_idx, "is_phishing"] = True
        sd_ids = devices_df.iloc[sd_idx]["device_id"].tolist()

        # Shared IPs
        n_si = int(rng.integers(*SHARED_IPS_PER_CAMPAIGN))
        si_idx = rng.choice(NUM_IPS, size=n_si, replace=False)
        ips_df.loc[si_idx, "is_phishing"] = True
        si_ids = ips_df.iloc[si_idx]["ip_id"].tolist()

        # Shared URLs
        n_su = int(rng.integers(*SHARED_URLS_PER_CAMPAIGN))
        su_idx = rng.choice(NUM_URLS, size=n_su, replace=False)
        urls_df.loc[su_idx, "is_phishing"] = True
        su_ids = urls_df.iloc[su_idx]["url_id"].tolist()

        # Link campaign phones to shared resources
        for pid in camp_phone_ids:
            for did in rng.choice(sd_ids, size=min(n_sd, 2), replace=False):
                camp_pd_links.append({"phone_id": pid, "device_id": did})
            camp_pi_links.append({"phone_id": pid, "ip_id": rng.choice(si_ids)})
            for uid in su_ids:
                camp_pu_links.append({"phone_id": pid, "url_id": uid})

        # Generate campaign calls (vectorized per phone)
        for pid in camp_phone_ids:
            num_calls = int(rng.integers(*CALLS_PER_CAMPAIGN_PHONE))
            # 70% intra-campaign, 30% cross
            targets = []
            for _ in range(num_calls):
                if random.random() < 0.7:
                    targets.append(rng.choice(camp_phone_idx))
                else:
                    targets.append(rng.integers(0, n_phones))

            days = rng.integers(0, NUM_SIMULATION_DAYS, size=num_calls)
            hours = rng.integers(0, 24, size=num_calls)
            durations = np.maximum(10, np.minimum(rng.exponential(120, size=num_calls).astype(int), 1800))

            for t_idx in range(num_calls):
                campaign_calls.append({
                    "call_id": f"C-{len(campaign_calls):08d}",
                    "source_phone": pid,
                    "target_phone": phones_df.iloc[targets[t_idx]]["phone_id"],
                    "day": int(days[t_idx]),
                    "hour": int(hours[t_idx]),
                    "duration_sec": int(durations[t_idx]),
                    "is_phishing": True,
                    "campaign_id": f"CAMP-{camp_idx:03d}",
                })

    print(f"[generate_data] Generated {len(campaign_calls)} campaign calls")

    # ---- Legitimate calls (vectorized) ----
    print(f"[generate_data] Generating legitimate calls...")
    legit_idx = phones_df.index[~phones_df["is_phishing"]].tolist()
    legit_ids = phones_df.iloc[legit_idx]["phone_id"].tolist()

    # Estimate total calls: phones × days × avg_calls_per_day
    calls_per_day = rng.integers(2, 13, size=(len(legit_idx), NUM_SIMULATION_DAYS))
    total_legit = int(calls_per_day.sum())
    print(f"[generate_data]   ~{total_legit:,} legitimate calls to generate...")

    # Flat generation approach
    legit_src = []
    legit_tgt = []
    legit_days = []
    legit_hours = []
    legit_dur = []

    for local_i, global_i in enumerate(legit_idx):
        pid = phones_df.iloc[global_i]["phone_id"]
        for day in range(NUM_SIMULATION_DAYS):
            nc = int(calls_per_day[local_i, day])
            for _ in range(nc):
                tgt_global = legit_idx[rng.integers(0, len(legit_idx))]
                legit_src.append(pid)
                legit_tgt.append(phones_df.iloc[tgt_global]["phone_id"])
                legit_days.append(day)
                legit_hours.append(int(rng.normal(14, 4) % 24))
                legit_dur.append(int(max(10, min(rng.normal(180, 60), 1800))))

    legit_calls_df = pd.DataFrame({
        "call_id": [f"C-{len(campaign_calls) + i:08d}" for i in range(len(legit_src))],
        "source_phone": legit_src,
        "target_phone": legit_tgt,
        "day": legit_days,
        "hour": legit_hours,
        "duration_sec": legit_dur,
        "is_phishing": False,
        "campaign_id": None,
    })

    print(f"[generate_data] Generated {len(legit_calls_df):,} legitimate calls")

    # ---- Combine ----
    calls_df = pd.concat([
        pd.DataFrame(campaign_calls),
        legit_calls_df,
    ], ignore_index=True)

    # Deduplicate entity assignments
    phone_device_df = pd.DataFrame(
        list({(r["phone_id"], r["device_id"]): r for r in pd_links + camp_pd_links}.values())
    )
    phone_ip_df = pd.DataFrame(
        list({(r["phone_id"], r["ip_id"]): r for r in pi_links + camp_pi_links}.values())
    )
    phone_url_df = pd.DataFrame(
        list({(r["phone_id"], r["url_id"]): r for r in pu_links + camp_pu_links}.values())
    )

    # ---- Summary ----
    n_phish_phones = int(phones_df["is_phishing"].sum())
    n_phish_calls = int(calls_df["is_phishing"].sum())
    n_total_calls = len(calls_df)

    print(f"\n{'='*60}")
    print(f"GENERATION SUMMARY")
    print(f"{'='*60}")
    print(f"Subscribers:       {len(subscribers):,}")
    print(f"Phone numbers:     {n_phones:,} (phishing: {n_phish_phones:,})")
    print(f"Devices:           {NUM_DEVICES:,} (phishing: {int(devices_df['is_phishing'].sum()):,})")
    print(f"IP addresses:      {NUM_IPS:,} (phishing: {int(ips_df['is_phishing'].sum()):,})")
    print(f"URLs:              {NUM_URLS:,} (phishing: {int(urls_df['is_phishing'].sum()):,})")
    print(f"Total calls:       {n_total_calls:,} (phishing: {n_phish_calls:,}, "
          f"legitimate: {n_total_calls - n_phish_calls:,})")
    print(f"Campaigns:         {NUM_PHISHING_CAMPAIGNS}")
    print(f"Simulation days:   {NUM_SIMULATION_DAYS}")
    print(f"{'='*60}\n")

    # ---- Write files ----
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    datasets = {
        "subscribers": subscribers,
        "phones": phones_df,
        "devices": devices_df,
        "ips": ips_df,
        "urls": urls_df,
        "calls": calls_df,
        "phone_device_links": phone_device_df,
        "phone_ip_links": phone_ip_df,
        "phone_url_links": phone_url_df,
    }

    for name, df in datasets.items():
        csv_path = out / f"{name}.csv"
        df.to_csv(csv_path, index=False)
        pq_path = out / f"{name}.parquet"
        df.to_parquet(pq_path, index=False)
        print(f"  Saved: {csv_path} ({len(df):,} rows)")

    print(f"\n[generate_data] Done. Files in {out}/")
    return datasets


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Generate synthetic telecom data for GraphVishingNet")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    generate_data(output_dir=args.output_dir, seed=args.seed)


if __name__ == "__main__":
    main()
