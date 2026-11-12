"""Step 0.3 - check every base model against every device budget (storage F, RAM S, latency T).

For uniform settings (all weights at 32/8/4/3 bits, KV cache at 32/8/4 bits, full context or a
64-token window) it computes
    storage = model file size (group-wise scales included)
    RAM     = weights (if the device keeps them in RAM) + KV cache + run.c activation buffers
    latency = per-token sum of the latency LUT (per-layer options, all heads kept)
and marks which budgets are met. This is the starting point the joint allocation (Step 2) improves.

Output: reports/budget_check.csv and reports/budget_check.md
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import step0_config as C

HERE = Path(__file__).resolve().parent
GS = C.LUT_GROUP_SIZE


def storage_bytes(cfg, bits):
    mats = cfg.vocab_size * cfg.dim + cfg.n_layers * (2 * cfg.dim * cfg.dim + 2 * cfg.dim * cfg.kv_dim
                                                      + 3 * cfg.dim * cfg.hidden_dim)
    norms = (2 * cfg.n_layers + 1) * cfg.dim
    scales = 0 if bits == 32 else mats // GS * 4
    return 28 + mats * bits // 8 + scales + norms * 4


def clustered_bytes(cfg, k):
    """k-means clustering: log2(k)-bit index per weight + one float32 codebook of k values per matrix."""
    mats = cfg.vocab_size * cfg.dim + cfg.n_layers * (2 * cfg.dim * cfg.dim + 2 * cfg.dim * cfg.kv_dim
                                                      + 3 * cfg.dim * cfg.hidden_dim)
    n_mat = 1 + 7 * cfg.n_layers
    norms = (2 * cfg.n_layers + 1) * cfg.dim
    return 28 + mats * K_BITS[k] // 8 + n_mat * k * 4 + norms * 4


K_BITS = {16: 4, 8: 3}
FORMATS = [(b, f"w{b}", b) for b in C.LUT_BITS] + [(f"k{k}", f"wk{k}", None) for k in C.CLUSTER_KS]


def kv_bytes(cfg, kv_bits, ctx):
    data = 2 * cfg.n_layers * ctx * cfg.kv_dim * kv_bits // 8
    scales = 0 if kv_bits == 32 else cfg.n_layers * (cfg.kv_dim + ctx) * 4  # key per-channel, value per-token
    return data + scales


def act_bytes(cfg, ctx):  # run.c RunState: x xb xb2 q (dim), hb hb2 (hidden), att (heads x ctx), logits
    return 4 * (4 * cfg.dim + 2 * cfg.hidden_dim + cfg.n_heads * ctx + cfg.vocab_size)


def load_lut(dev):
    p = C.LUT_DIR / f"lut_{dev}_per_layer.csv"
    if not p.exists():
        return None
    lut = {}
    with open(p) as f:
        for r in csv.DictReader(f):
            if r["layer"] in ("-1", "0"):
                lut[(r["model"], r["component"], r["option"])] = float(r["latency_us"])
    return lut


def main():
    C.ensure_dirs()
    budgets = json.loads((HERE / "device_budgets.json").read_text())["devices"]
    available = sorted(p.name[4:-14] for p in C.LUT_DIR.glob("lut_*_per_layer.csv"))
    rows = []
    for dev, b in budgets.items():
        lut_dev = b["lut_device"] if b["lut_device"] in available else (available[0] if available else None)
        lut = load_lut(lut_dev) if lut_dev else None
        for name, cfg in C.MODELS.items():
            for bits, key, ubits in FORMATS:
                for kvb in (32, 8, 4):
                    for ctx in (cfg.max_seq_len, 64):
                        st = storage_bytes(cfg, ubits) if ubits else clustered_bytes(cfg, int(bits[1:]))
                        ram = kv_bytes(cfg, kvb, ctx) + act_bytes(cfg, ctx) + (st if b["weights_in_ram"] else 0)
                        lat = None
                        if lut:
                            a = lut.get((name, "attn", f"{key}_kv{kvb}_heads{cfg.n_heads}"))
                            m = lut.get((name, "mlp", f"{key}_full"))
                            h = lut.get((name, "head", key))
                            if None not in (a, m, h):
                                lat = (cfg.n_layers * (a + m) + h) / 1000
                        rows.append({
                            "device": dev, "model": name, "params": cfg.to_dict()["n_params"],
                            "weight_bits": bits, "kv_bits": kvb, "context": ctx,
                            "storage_MB": round(st / 2**20, 3), "ram_KB": round(ram / 1024, 1),
                            "latency_ms_per_token": round(lat, 3) if lat is not None else "",
                            "latency_source": "" if lat is None else ("measured" if lut_dev == b["lut_device"] else f"proxy:{lut_dev}"),
                            "fits_F": st <= b["storage_F_bytes"], "fits_S": ram <= b["ram_S_bytes"],
                            "fits_T": "" if lat is None else lat <= b["latency_T_ms_per_token"],
                        })
    rows = [dict(r, fits_all=bool(r["fits_F"] and r["fits_S"] and r["fits_T"] is not False)) for r in rows]

    out = C.REPORT_DIR / "budget_check.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    md = ["# Step 0 - budget check (uniform settings, full context)", ""]
    for dev, b in budgets.items():
        md += [f"## {dev}: {b['label']}",
               f"F = {b['storage_F_bytes'] / 2**20:.1f} MB, S = {b['ram_S_bytes'] / 1024:.0f} KB, "
               f"T = {b['latency_T_ms_per_token']} ms/token", "",
               "| model | weights | KV | storage MB | RAM KB | ms/token | F | S | T |", "|---|---|---|---|---|---|---|---|---|"]
        for r in rows:
            if r["device"] == dev and r["context"] == C.SEQ_LEN and r["kv_bits"] in (32, 8):
                ok = lambda v: "-" if v == "" else ("yes" if v else "no")  # noqa: E731
                md.append(f"| {r['model']} | {r['weight_bits']}{'b' if isinstance(r['weight_bits'], int) else ''} | {r['kv_bits']}b | {r['storage_MB']} | {r['ram_KB']} | "
                          f"{r['latency_ms_per_token'] or '-'}{' (' + r['latency_source'] + ')' if r['latency_source'].startswith('proxy') else ''} | "
                          f"{ok(r['fits_F'])} | {ok(r['fits_S'])} | {ok(r['fits_T'])} |")
        md.append("")
    (C.REPORT_DIR / "budget_check.md").write_text("\n".join(md))
    print("\n".join(md))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
