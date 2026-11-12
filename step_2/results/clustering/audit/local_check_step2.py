"""Local checks for the Step 2 clustering changes that need no NumPy / TF (numpy is stubbed; nothing numeric uses it)."""
import json
import sys
import types
from pathlib import Path

sys.modules["numpy"] = types.ModuleType("numpy")  # step2_allocate imports numpy at module level only
ROOT = Path(r"C:\Users\sudha\Desktop\Llm_evaluation")
sys.path.insert(0, str(ROOT / "step_2"))
import step2_config as C  # noqa: E402
import step2_allocate as S2  # noqa: E402

ok = True
for name, cfg in C.C0.MODELS.items():
    lut = S2.load_lut("kaggle_cpu", name)
    for cl in (False, True):
        for score in ("out_err", "kl"):
            S, order = S2.load_scores(name, cluster=cl, score=score)
            for kv in ("kv32", "kv8", "kv4"):
                g = S2.build_groups(cfg, S, lut, kv, cluster=cl)
                n = [len(x) for x in g]
            print(f"{name} cluster={cl} score={score}: {len(S)} scores, options per group {n[:2]} (head, layer)")
    # published option names unchanged when cluster is off
    S, _ = S2.load_scores(name)
    off = S2.build_groups(cfg, S, lut, "kv8")
    on = S2.build_groups(cfg, S2.load_scores(name, cluster=True)[0], lut, "kv8", cluster=True)
    names_off = [{o["name"] for o in g} for g in off]
    names_on = [{o["name"] for o in g} for g in on]
    assert all(a <= b for a, b in zip(names_off, names_on)), "cluster-on space must contain the published options"
    pub = json.loads((ROOT / "step_2" / "results" / name / "F15.json").read_text())
    for m in ("ilp", "ilp_refined"):
        for row, g in zip(pub["methods"][m]["layers"], names_off):
            assert row["name"] in g, (m, row["name"])
    # identical numbers for published options in both spaces
    by_on = [{o["name"]: o for o in g} for g in on]
    for g_off, g_on in zip(off, by_on):
        for o in g_off:
            p = g_on[o["name"]]
            assert all(o[k] == p[k] for k in ("S", "storage", "lat", "kv")), o["name"]
    for sb in (4, 2):
        C.SCALE_BYTES = sb
        r = S2.storage_checks(cfg, S2.load_scores(name, cluster=True)[0], lut)
        print(f"   K2 asserts pass, scale bytes {sb}: {r}")
    C.SCALE_BYTES = 4
    # K2 second half: uniform storage = the published JSON values
    for sc in ("F30", "F20", "F15", "rpi3bplus_kv8"):
        rec = json.loads((ROOT / "step_2" / "results" / name / f"{sc}.json").read_text())
        u = rec["methods"].get("uniform")
        if u:
            b = u["bits"]
            want = S2.storage_checks(cfg, S2.load_scores(name, cluster=True)[0], lut)[f"uniform_w{b}"]
            print(f"   {sc} published uniform w{b}: {u['storage_bytes']} vs model {want}: {u['storage_bytes'] == want}")
            ok &= u["storage_bytes"] == want
    # a few cluster option values
    o = by_on[1][f"ak16h{cfg.n_heads}_mk8"]
    print("   example", o["name"], {k: o[k] for k in ("S", "storage", "lat", "kv", "n_cluster")})
print("ALL OK" if ok else "MISMATCH")
