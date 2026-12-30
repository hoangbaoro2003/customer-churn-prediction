"""Shared config, paths, logging, plotting helpers and business-value maths.

Everything that more than one notebook / script needs lives here so the numbers in the
notebooks, the dashboard and the reports always agree. Tunable values come from ``config.yaml``.
"""
from __future__ import annotations

import copy
import json
import logging
import os
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "config.yaml"


@lru_cache(maxsize=8)
def _read_config(path: str) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load YAML configuration (returns a private copy, safe to mutate)."""
    return copy.deepcopy(_read_config(str(Path(config_path) if config_path else CONFIG_PATH)))


def resolve_path(p: str | Path) -> Path:
    """Relative paths are anchored at the project root; absolute paths are kept."""
    p = Path(p)
    return p if p.is_absolute() else PROJECT_ROOT / p


CONFIG = load_config()

# --------------------------------------------------------------------------- #
# Paths & constants (all derived from config.yaml)
# --------------------------------------------------------------------------- #
DATA_RAW = resolve_path(CONFIG["paths"]["raw_data"])
DATA_PROCESSED = resolve_path(CONFIG["paths"]["processed_dir"])
MODELS_DIR = resolve_path(CONFIG["paths"]["models_dir"])
FIGURES_DIR = resolve_path(CONFIG["paths"]["figures_dir"])
REPORTS_DIR = resolve_path(CONFIG["paths"]["reports_dir"])
LOGS_DIR = resolve_path(CONFIG["paths"]["logs_dir"])

RANDOM_STATE = CONFIG["data"]["random_state"]
TEST_SIZE = CONFIG["data"]["test_size"]
TARGET = CONFIG["data"]["target"]
ID_COL = CONFIG["data"]["id_col"]
RISK_TIER_EDGES = CONFIG["model"]["risk_tier_edges"]
RISK_CUT = CONFIG["segments"]["risk_cut"]


def ensure_dirs() -> None:
    for d in (DATA_PROCESSED, MODELS_DIR, FIGURES_DIR, REPORTS_DIR):
        d.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------- #
# Logging
# --------------------------------------------------------------------------- #
def setup_logging(config: dict | None = None, to_file: bool = True) -> None:
    """Configure the root logger (console + optional ``logs/pipeline.log``). Safe to call repeatedly."""
    cfg = config or CONFIG
    log_cfg = cfg.get("logging", {})
    level = getattr(logging, str(log_cfg.get("level", "INFO")).upper(), logging.INFO)
    fmt = log_cfg.get("format", "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s")
    datefmt = log_cfg.get("datefmt", "%Y-%m-%d %H:%M:%S")

    logging.basicConfig(level=level, format=fmt, datefmt=datefmt, force=True)  # force=True replaces old handlers -> no duplicates
    if to_file:
        logs_dir = resolve_path(cfg.get("paths", {}).get("logs_dir", "logs"))
        logs_dir.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(logs_dir / "pipeline.log", encoding="utf-8")
        fh.setFormatter(logging.Formatter(fmt, datefmt))
        logging.getLogger().addHandler(fh)


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def save_fig(fig, name: str, dpi: int = 130) -> Path:
    """Save a matplotlib figure into figures/ and return its path."""
    ensure_dirs()
    path = FIGURES_DIR / f"{name}.png"
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    return path


def save_json(obj: dict, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=float)


def load_json(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def set_plot_style() -> None:
    import matplotlib.pyplot as plt
    import seaborn as sns

    sns.set_theme(style="whitegrid", context="notebook", palette="deep")
    plt.rcParams.update(
        {
            "figure.dpi": 100,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


# --------------------------------------------------------------------------- #
# Business-value maths
# --------------------------------------------------------------------------- #
_R = CONFIG["retention"]


@dataclass(frozen=True)
class RetentionAssumptions:
    """Illustrative economics of a retention campaign (defaults come from ``config.yaml``).

    These are ASSUMPTIONS, not facts from the dataset. Replace them with the
    operator's real numbers; the dashboard lets you change them interactively.
    """

    contact_cost: float = _R["contact_cost"]                    # $ per customer contacted (agent time / messaging)
    save_rate: float = _R["save_rate"]                          # share of would-be churners who stay after the offer
    discount_pct: float = _R["discount_pct"]                    # discount granted to anyone who takes the offer
    nonchurner_take_rate: float = _R["nonchurner_take_rate"]    # share of loyal customers who also take the discount ("leakage")
    horizon_months: int = _R["horizon_months"]                  # months of revenue credited for a saved customer

    def to_dict(self) -> dict:
        return asdict(self)


def customer_value(
    p_or_y: np.ndarray | pd.Series,
    monthly_charges: np.ndarray | pd.Series,
    a: RetentionAssumptions = RetentionAssumptions(),
) -> np.ndarray:
    """Net value of contacting each customer.

    Pass the *calibrated churn probability* for an expected value (new customers),
    or the true 0/1 label for a realised value (backtest on held-out data).

        value = -contact_cost
                + P(churn) * save_rate * M * H * (1 - discount)      # revenue kept
                - (1 - P(churn)) * take_rate * discount * M * H      # discount given to loyal customers
    """
    p = np.asarray(p_or_y, dtype=float)
    m = np.asarray(monthly_charges, dtype=float)
    h = a.horizon_months
    gain = p * a.save_rate * m * h * (1 - a.discount_pct)
    leakage = (1 - p) * a.nonchurner_take_rate * a.discount_pct * m * h
    return -a.contact_cost + gain - leakage


def targeting_curve(
    y_true: np.ndarray | pd.Series,
    p: np.ndarray | pd.Series,
    monthly_charges: np.ndarray | pd.Series,
    a: RetentionAssumptions = RetentionAssumptions(),
    ks: np.ndarray | None = None,
) -> pd.DataFrame:
    """Backtest: contact the top-k% riskiest customers, measure realised value.

    Returns precision, recall, lift and net value per k, plus the value of a
    random list of the same size for comparison.
    """
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(p, dtype=float)
    m = np.asarray(monthly_charges, dtype=float)
    n = len(y)
    order = np.argsort(-p, kind="stable")
    y_s, m_s = y[order], m[order]
    realised = customer_value(y_s, m_s, a)  # value if this customer is contacted
    cum_value = np.cumsum(realised)
    cum_pos = np.cumsum(y_s)
    base_rate = y.mean()
    total_pos = y.sum()
    all_value = customer_value(y, m, a).sum()

    if ks is None:
        ks = np.arange(0.01, 1.0001, 0.01)
    rows = []
    for k in ks:
        c = max(1, int(round(k * n)))
        prec = cum_pos[c - 1] / c
        rows.append(
            {
                "k": float(k),
                "n_contacted": c,
                "precision": prec,
                "recall": cum_pos[c - 1] / total_pos,
                "lift": prec / base_rate,
                "net_value": cum_value[c - 1],
                "random_net_value": all_value * c / n,
                "cost": c * a.contact_cost,
            }
        )
    return pd.DataFrame(rows)


def best_k(curve: pd.DataFrame) -> pd.Series:
    """Row of the targeting curve with the highest net value."""
    return curve.loc[curve["net_value"].idxmax()]


# --------------------------------------------------------------------------- #
# Retention playbook helpers (rules + optional LLM)
# --------------------------------------------------------------------------- #
# Maps an ACTIONABLE model driver to a concrete operational action (Vietnamese, as shown in the dashboard).
# Drivers an operator cannot act on (TotalCharges, gender, ...) are deliberately absent.
# These actions are HYPOTHESES to be A/B tested, not proven interventions.
DRIVER_ACTIONS: dict[str, str] = {
    "Contract": "Xem xét gói 12 tháng và ưu đãi phù hợp. Chỉ mở rộng ưu đãi sau khi thử nghiệm.",
    "tenure": "Với khách mới, thử quy trình chào mừng và hỏi thăm vào tháng 1, 3 và 6.",
    "InternetService": "Kiểm tra chất lượng kết nối và mức độ phù hợp của gói Internet.",
    "PaymentMethod": "Hướng dẫn khách bật thanh toán tự động; đo tỷ lệ sử dụng sau chiến dịch.",
    "TechSupport": "Thử tặng TechSupport trong 3 tháng cho một nhóm nhỏ trước.",
    "OnlineSecurity": "Thử tặng OnlineSecurity trong 3 tháng cho một nhóm nhỏ trước.",
    "MonthlyCharges": "Rà soát hóa đơn và gói dịch vụ; chỉ đề xuất đổi gói khi phù hợp nhu cầu.",
    "SeniorCitizen": "Hỏi khách muốn được hỗ trợ qua điện thoại, tại cửa hàng hay kênh trực tuyến.",
    "Partner": "Hỏi khách có nhu cầu gói gia đình hoặc nhiều đường dây hay không.",
    "Dependents": "Hỏi khách có nhu cầu gói gia đình hoặc nhiều đường dây hay không.",
}
DEFAULT_ACTION = "Liên hệ để tìm hiểu nhu cầu trước khi đề xuất thay đổi dịch vụ."


def recommended_actions(top_drivers: list[str], n: int = 2) -> list[str]:
    """Up to ``n`` distinct actions for a customer's top risk-increasing drivers (in driver order)."""
    out: list[str] = []
    for d in top_drivers:
        action = DRIVER_ACTIONS.get(d)
        if action and action not in out:
            out.append(action)
        if len(out) == n:
            break
    return out or [DEFAULT_ACTION]


def recommended_action(top_drivers: list[str]) -> str:
    """Primary action only."""
    return recommended_actions(top_drivers, 1)[0]


def build_playbook_prompt(segments: list[dict], assumptions: RetentionAssumptions) -> str:
    """Prompt asking an LLM to turn segment statistics into a retention playbook."""
    return (
        "You are a senior retention strategist at a telecom operator.\n"
        "Below are data-derived segments of high-risk customers (churn probabilities are calibrated; "
        "figures come from a held-out test set). Write a retention playbook in Markdown.\n"
        "For EACH segment give: (1) who they are, (2) the likely reason they leave, grounded ONLY in the "
        "statistics provided, (3) one primary action and one fallback action, (4) the channel and timing, "
        "(5) the KPI to track. Do not invent numbers. Do not overstate certainty; where evidence is weak say so. "
        "Keep the tone professional and concise.\n\n"
        f"Campaign economics (illustrative): {json.dumps(assumptions.to_dict())}\n\n"
        f"Segments (JSON):\n{json.dumps(segments, indent=2, default=float)}\n"
    )


def generate_playbook_llm(prompt: str, model: str | None = None, max_tokens: int = 2500) -> str | None:
    """Call the Anthropic API if ANTHROPIC_API_KEY is set; otherwise return None.

    The caller falls back to the deterministic rule-based playbook when None.
    """
    if not os.getenv("ANTHROPIC_API_KEY"):
        return None
    try:
        import anthropic

        client = anthropic.Anthropic()
        msg = client.messages.create(
            model=model or os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5-5"),
            max_tokens=max_tokens,
            messages=[{"role": "user", "content": prompt}],
        )
        return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
    except Exception as exc:  # network / auth / quota: never break the pipeline
        print(f"[warn] LLM playbook generation failed ({exc}); using rule-based fallback.")
        return None
