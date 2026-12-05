import sys, io, contextlib
sys.path.insert(0, "."); sys.path.insert(0, "scripts")
from collect_sim_demos import spec_for
from envs.vla_scene import VlaScene, run_expert
for i in [int(x) for x in sys.argv[1:]]:
    sc = VlaScene(spec_for("test_scene", i))
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            rec, res = run_expert(sc, verbose=True)
    finally:
        sc.close()
    out = buf.getvalue().splitlines()
    print(i, res["expert_reached"], res["target_edge_m"], "no-path lines:", sum("no path" in l.lower() for l in out))
    print("   ", [l for l in out if "path" in l.lower()][:3])
