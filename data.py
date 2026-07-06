"""
Network intrusion dataset loaders, IoC extractor, and non-IID client partitioner.

Supported datasets
------------------
CTU-13 (default)
  data_dir/
    1/capture20110810.binetflow
    2/capture20110811.binetflow
    ...

UNSW-NB15
  data_dir/
    UNSW-NB15_1.csv          # may or may not have column headers
    UNSW-NB15_2.csv
    ...
  Optional: NUSW-NB15_features.csv  (ignored; column list is hardcoded below)

All loaders produce a DataFrame with the canonical columns consumed by
featurize(), extract_ioc(), and partition_clients():
  Dur, TotPkts, TotBytes, SrcBytes, Proto, SrcAddr, DstAddr, y,
  campaign_id, scenario

CTU-13 binetflow columns (tab or comma separated):
  StartTime, Dur, Proto, SrcAddr, Sport, Dir, DstAddr, Dport,
  State, sTos, dTos, TotPkts, TotBytes, SrcBytes, Label
"""

import os
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


NUMERIC_FEATURES = ["Dur", "TotPkts", "TotBytes", "SrcBytes"]
PROTO_MAP = {"tcp": 0, "udp": 1, "icmp": 2}


@dataclass
class Indicator:
    ip: str
    campaign_id: int       # ground-truth campaign (never transmitted to server)
    confidence: float = 1.0  # STIX confidence c_k in [0,1]
    issued_round: int = 0    # round t_k at which the indicator became valid


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

def _parse_label(label: str) -> int:
    """Return binary label: 1 if botnet traffic, 0 otherwise."""
    return 1 if "botnet" in str(label).lower() else 0


def load_ctu13(data_dir: str, sample_frac: float = 1.0) -> pd.DataFrame:
    """
    Walks CTU-13-Dataset/{1..13}/*.binetflow.
    Uses the subdirectory number as scenario_id for stable campaign identity.
    """
    frames = []
    for root, dirs, files in os.walk(data_dir):
        dirs.sort(key=lambda d: int(d) if d.isdigit() else 0)
        for fname in sorted(f for f in files if f.endswith(".binetflow")):
            path = os.path.join(root, fname)
            # scenario_id from parent folder name (e.g. "1", "2", ...)
            folder = os.path.basename(root)
            scenario_id = int(folder) if folder.isdigit() else hash(folder) % 100

            try:
                df = pd.read_csv(path, low_memory=False)
            except Exception as e:
                print(f"  Skipping {path}: {e}")
                continue

            df.columns = df.columns.str.strip()
            if "Label" not in df.columns:
                print(f"  Skipping {path}: no Label column")
                continue

            df["y"] = df["Label"].map(_parse_label).astype(int)
            df["campaign_id"] = scenario_id
            df["scenario"] = scenario_id
            if sample_frac < 1.0:
                df = df.sample(frac=sample_frac, random_state=42)
            frames.append(df)
            print(f"  Loaded scenario {scenario_id}: {fname} ({len(df):,} rows)")

    if not frames:
        raise FileNotFoundError(f"No .binetflow files found under {data_dir}")
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------------------
# Featurization
# ---------------------------------------------------------------------------

def featurize(df: pd.DataFrame, scaler: StandardScaler = None) -> Tuple[np.ndarray, np.ndarray, StandardScaler]:
    X = df[NUMERIC_FEATURES].copy().fillna(0)
    X["proto"] = df["Proto"].str.lower().str.strip().map(
        lambda p: PROTO_MAP.get(p, 3)
    )
    X = X.values.astype(np.float32)

    if scaler is None:
        scaler = StandardScaler()
        X = scaler.fit_transform(X)
    else:
        X = scaler.transform(X)

    y = df["y"].values.astype(np.int64)
    return X, y, scaler


# ---------------------------------------------------------------------------
# IoC extraction
# ---------------------------------------------------------------------------

def extract_ioc(df: pd.DataFrame, issued_round: int = 0,
                include_dst: bool = False) -> List[Indicator]:
    """
    Derive IP-based IoC from local botnet flows.

    Confidence c_k is set from match-count via a log-normalised sigmoid:
    indicators backed by many flow observations get confidence near 1, while
    one-off matches get fractional confidence.  This populates the STIX
    confidence field that Eq. (2) uses as a per-anchor contrastive weight;
    in deployment c_k would come directly from the upstream CTI feed.

    Args:
        issued_round: t_k for every indicator in this batch (default 0).
                      Real STIX feeds carry per-indicator timestamps;
                      simulation issues all indicators at federation start.
        include_dst:  also extract DstAddr of botnet flows (e.g. C2 servers).
    """
    botnet = df[df["y"] == 1]
    if botnet.empty:
        return []

    grouped_src = botnet.groupby("SrcAddr").agg(
        count=("SrcAddr", "count"),
        campaign_id=("campaign_id", lambda x: x.mode().iloc[0]),
    )
    max_log = float(np.log1p(grouped_src["count"].max()))
    indicators = [
        Indicator(
            ip=str(ip),
            campaign_id=int(row["campaign_id"]),
            confidence=float(np.log1p(row["count"]) / max_log) if max_log > 0 else 1.0,
            issued_round=issued_round,
        )
        for ip, row in grouped_src.iterrows()
    ]

    if include_dst and "DstAddr" in df.columns:
        grouped_dst = botnet.groupby("DstAddr").agg(
            count=("DstAddr", "count"),
            campaign_id=("campaign_id", lambda x: x.mode().iloc[0]),
        )
        max_log_dst = float(np.log1p(grouped_dst["count"].max()))
        existing_ips = {ind.ip for ind in indicators}
        indicators += [
            Indicator(
                ip=str(ip),
                campaign_id=int(row["campaign_id"]),
                confidence=float(np.log1p(row["count"]) / max_log_dst) if max_log_dst > 0 else 1.0,
                issued_round=issued_round,
            )
            for ip, row in grouped_dst.iterrows()
            if str(ip) not in existing_ips
        ]

    return indicators


def match_ioc(df: pd.DataFrame, iocs: List[Indicator]) -> pd.DataFrame:
    """Return rows whose SrcAddr or DstAddr matches any IoC."""
    if not iocs:
        return df.iloc[0:0]
    ips = {ioc.ip for ioc in iocs}
    mask = df["SrcAddr"].isin(ips) | df["DstAddr"].isin(ips)
    return df[mask]


def extract_ioc_mask(df: pd.DataFrame, iocs: List[Indicator],
                     bidirectional: bool = False) -> np.ndarray:
    """
    Boolean mask over all rows of df: True where the flow matches any IoC IP.

    Args:
        bidirectional: when True, match both SrcAddr and DstAddr (captures
                       flows to known C2 servers in addition to flows from
                       attacker IPs).  Default False retains the original
                       SrcAddr-only behaviour (stricter, lower false-positive
                       rate for standard training).
    """
    if not iocs:
        return np.zeros(len(df), dtype=bool)
    ips = {ioc.ip for ioc in iocs}
    src_match = df["SrcAddr"].isin(ips).values
    if bidirectional and "DstAddr" in df.columns:
        dst_match = df["DstAddr"].isin(ips).values
        return src_match | dst_match
    return src_match


def extract_ioc_weights(df: pd.DataFrame, iocs: List[Indicator],
                        current_round: int, alpha: float,
                        bidirectional: bool = False) -> np.ndarray:
    """
    Per-row contrastive weight w_a = c_k * exp(-alpha * (t - t_k)) for the
    indicator that matched the flow.  Implements the weighting in Eq. (2):
    flows matched by high-confidence and recently-issued indicators contribute
    proportionally more to the contrastive objective.

    When alpha == 0 and all confidences == 1, this reduces to a uniform
    indicator function and the loss matches the unweighted SupCon baseline.

    Multi-match resolution: a flow that matches multiple indicators takes the
    maximum weight (the most-confident, freshest evidence wins).

    Returns float32 weights of shape (len(df),); zero on non-IoC flows.
    """
    if not iocs:
        return np.zeros(len(df), dtype=np.float32)

    # ip -> max(c_k * exp(-alpha * max(0, t - t_k))) across indicators with that ip
    ip_weight: dict = {}
    for ioc in iocs:
        delta = max(0, current_round - ioc.issued_round)
        w = float(ioc.confidence) * float(np.exp(-alpha * delta))
        if (ioc.ip not in ip_weight) or (w > ip_weight[ioc.ip]):
            ip_weight[ioc.ip] = w

    src_w = df["SrcAddr"].map(ip_weight).fillna(0.0).values.astype(np.float32)
    if bidirectional and "DstAddr" in df.columns:
        dst_w = df["DstAddr"].map(ip_weight).fillna(0.0).values.astype(np.float32)
        return np.maximum(src_w, dst_w)
    return src_w


# ---------------------------------------------------------------------------
# Non-IID partitioning
# ---------------------------------------------------------------------------

def partition_clients(df: pd.DataFrame, n_clients: int = 10,
                      seed: int = 42) -> List[pd.DataFrame]:
    """
    Split each scenario into 3 chunks; assign chunks to clients round-robin
    with a random offset per scenario so each client ends up with data from
    3-5 scenarios but never a complete view of any single one.
    """
    rng = np.random.default_rng(seed)
    buckets: List[List[pd.DataFrame]] = [[] for _ in range(n_clients)]

    for scenario_id in df["scenario"].unique():
        sdf = df[df["scenario"] == scenario_id].sample(frac=1, random_state=seed)
        idx_splits = np.array_split(np.arange(len(sdf)), 3)
        # skip empty splits (occurs when scenario has < 3 rows after subsampling)
        chunks = [sdf.iloc[idx] for idx in idx_splits if len(idx) > 0]
        if not chunks:
            continue
        start = int(rng.integers(0, n_clients))
        for j, chunk in enumerate(chunks):
            buckets[(start + j) % n_clients].append(chunk)

    partitions = []
    for bucket in buckets:
        partitions.append(pd.concat(bucket, ignore_index=True) if bucket
                          else df.iloc[0:0])
    return partitions


# ---------------------------------------------------------------------------
# UNSW-NB15 loader
# ---------------------------------------------------------------------------

# UNSW-NB15 CSV files are sometimes distributed without column headers.
# Column order matches the official feature description (49 features + label).
_UNSWNB15_COLS = [
    "srcip", "sport", "dstip", "dsport", "proto", "state",
    "dur", "sbytes", "dbytes", "sttl", "dttl", "sloss", "dloss",
    "service", "Sload", "Dload", "Spkts", "Dpkts", "swin", "dwin",
    "stcpb", "dtcpb", "smeansz", "dmeansz", "trans_depth", "res_bdy_len",
    "Sjit", "Djit", "Stime", "Ltime", "Sintpkt", "Dintpkt",
    "tcprtt", "synack", "ackdat", "is_sm_ips_ports", "ct_state_ttl",
    "ct_flw_http_mthd", "is_ftp_login", "ct_ftp_cmd", "ct_srv_src",
    "ct_srv_dst", "ct_dst_ltm", "ct_src_ltm", "ct_src_dport_ltm",
    "ct_dst_sport_ltm", "ct_dst_src_ltm", "attack_cat", "label",
]

# 9 attack families present in UNSW-NB15 (Normal → campaign 0)
_ATTACK_CAT_MAP: dict = {
    "normal":        0,
    "fuzzers":       1,
    "analysis":      2,
    "backdoors":     3,
    "dos":           4,
    "exploits":      5,
    "generic":       6,
    "reconnaissance":7,
    "shellcode":     8,
    "worms":         9,
}


def load_unswnb15(data_dir: str, sample_frac: float = 1.0) -> pd.DataFrame:
    """
    Load UNSW-NB15 CSV parts and return a DataFrame in the canonical schema.

    Column mapping
    --------------
    srcip          → SrcAddr
    dstip          → DstAddr
    proto          → Proto  (string; featurize() applies PROTO_MAP)
    dur            → Dur
    Spkts + Dpkts  → TotPkts
    sbytes + dbytes→ TotBytes
    sbytes         → SrcBytes
    label          → y      (1 = attack, 0 = normal)
    attack_cat     → campaign_id  (int; 0 = normal, 1-9 = attack family)
    attack_cat     → scenario     (same as campaign_id for non-IID splits)
    """
    csv_files = sorted(
        f for f in os.listdir(data_dir)
        if f.lower().startswith("unsw-nb15_") and f.lower().endswith(".csv")
    )
    if not csv_files:
        raise FileNotFoundError(f"No UNSW-NB15_*.csv files found in {data_dir}")

    frames = []
    for fname in csv_files:
        path = os.path.join(data_dir, fname)
        try:
            raw = pd.read_csv(path, low_memory=False)
        except Exception as e:
            print(f"  Skipping {path}: {e}")
            continue

        raw.columns = raw.columns.str.strip()

        # Detect whether headers are present: if the first column is not the
        # expected "srcip" name (e.g. it's an IP address), the file has no header.
        if raw.columns[0].strip().lower() != "srcip":
            if len(raw.columns) == len(_UNSWNB15_COLS):
                raw.columns = _UNSWNB15_COLS
            else:
                print(f"  Skipping {path}: unexpected column count ({len(raw.columns)})")
                continue

        # Lower-case column names for uniformity
        raw.columns = raw.columns.str.lower()

        required = {"srcip", "dstip", "proto", "dur", "sbytes", "dbytes",
                    "spkts", "dpkts", "attack_cat", "label"}
        missing = required - set(raw.columns)
        if missing:
            print(f"  Skipping {path}: missing columns {missing}")
            continue

        df = pd.DataFrame()
        df["SrcAddr"]     = raw["srcip"].astype(str)
        df["DstAddr"]     = raw["dstip"].astype(str)
        df["Proto"]       = raw["proto"].astype(str).str.lower().str.strip()
        df["Dur"]         = pd.to_numeric(raw["dur"],    errors="coerce").fillna(0)
        df["TotPkts"]     = (pd.to_numeric(raw["spkts"], errors="coerce").fillna(0)
                             + pd.to_numeric(raw["dpkts"], errors="coerce").fillna(0))
        df["TotBytes"]    = (pd.to_numeric(raw["sbytes"], errors="coerce").fillna(0)
                             + pd.to_numeric(raw["dbytes"], errors="coerce").fillna(0))
        df["SrcBytes"]    = pd.to_numeric(raw["sbytes"], errors="coerce").fillna(0)
        df["y"]           = pd.to_numeric(raw["label"],  errors="coerce").fillna(0).astype(int)
        df["campaign_id"] = (raw["attack_cat"].astype(str)
                                .str.strip().str.lower()
                                .map(lambda c: _ATTACK_CAT_MAP.get(c, 0))
                                .astype(int))
        df["scenario"]    = df["campaign_id"]   # treat attack family as scenario

        if sample_frac < 1.0:
            df = df.sample(frac=sample_frac, random_state=42)

        frames.append(df)
        print(f"  Loaded {fname}: {len(df):,} rows, "
              f"{df['y'].sum():,} attacks, "
              f"{df['campaign_id'].nunique()} campaigns")

    if not frames:
        raise ValueError("No usable UNSW-NB15 files found.")
    return pd.concat(frames, ignore_index=True)


def dominant_campaign(df: pd.DataFrame) -> int:
    """Most frequent campaign_id among botnet rows — used as client's true label."""
    botnet = df[df["y"] == 1]
    if botnet.empty:
        return -1
    return int(botnet["campaign_id"].mode().iloc[0])
