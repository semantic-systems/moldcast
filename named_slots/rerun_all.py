#!/usr/bin/env python
"""
rerun_all.py - every experiment of the paper from scratch: as SLURM jobs where sbatch exists, otherwise
(or with LOCAL=1) directly on this machine's GPUs.

    python rerun_all.py setup      ONCE, with internet: models, data, SparseCL's and the linker's environments
    python rerun_all.py check      are the environments, GPUs, data and disk space ready? (seconds)
    python rerun_all.py run        SLURM: submit everything (one job per task, with dependencies) and return
                                   no SLURM: run everything here; start it inside tmux
    python rerun_all.py status     what is finished, running, failed or waiting (from another terminal)
    python rerun_all.py collect    small result files -> shared_results/ (run does this at the end, too)

Results of earlier runs are moved to before_rerun/ at the first start, so nothing old is reused.
It only calls run_all.sh, run_acl.sh and the scripts behind them, with their settings unchanged. A task
starts as soon as the tasks it needs are finished and a GPU is free. A failed task is tried once more; if it
fails again, only the tasks that need it are held back. Running the same command again continues where it
stopped: nothing that is finished is repeated.

    SLURM:       GPU="--gpus-per-node=1 --partition=gpu" (sbatch options), CPUS=8, MEM=64G, TIME=12:00:00
    no SLURM:    GPUS=0,1,3   which GPUs to use (default: every GPU that is idle at the start). GPUS=0,0 runs two tasks at a time on GPU 0.
    ONLY=core    leave out the appendix experiments: round 1 on all 33 relations, the learned subject
                 gate, the second T-REx version (default: core first, then these)

Downloaded models: hf_cache/. State and logs: rerun_logs/. The result files of November are copied to results_nov2026/ first.
"""
import fcntl
import functools
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tarfile
import time

os.chdir(os.path.dirname(os.path.abspath(__file__)))
S = (0, 1, 2)
BGE = os.environ.get("BGE", "BAAI/bge-base-en-v1.5")
LOGS = "rerun_logs"
STATES = f"{LOGS}/state"             # one small file per task: jobs on several nodes write them
SLURM = os.environ.get("LOCAL") != "1" and shutil.which("sbatch") is not None
OLD = "results_nov2026"
CF, NT = "counterfact2", "trex2"
ARMS = ("prop", "free", "sd", "routed", "shuffled_sd", "shuffled_routed")
NARMS = ("sd", "routed", "free", "shuffled_sd")
ABL = ("abl_sigmoid", "abl_joint", "abl_unbounded")
BOUND = ("sd_bound", "routed_bound", "shuffled_sd_bound", "shuffled_routed_bound")
SCL = "sparsecl_repo/results/{ds}-bge-sparsity-s{s}/config.json"
last = lambda base, arm, s, f: f"{base}/{arm}_s{s}/last/{f}"


# ---------------------------------------------------------------- the tasks
def tasks():
    T = []

    def add(name, needs, out, cmd, env=None, lock=None, extra=False):
        T.append(dict(name=name, needs=needs, out=out, cmd=cmd, env=env or {}, lock=lock, extra=extra))
    every = lambda p: [f"{p}_s{s}" for s in S]

    # benchmarks and cosine baselines (SEEDS=" ": build only, no models)
    add("build_cf2", [], [f"data/{CF}_labels.json", "results/cosine_cf2.json"], "bash run_all.sh ours", dict(SEEDS=" "))
    add("build_trex2", ["build_cf2"], [f"data/{NT}_labels.json", f"results/cosine_{NT}.json", f"results/entity_gate_cosine_{NT}.json"],
        "bash run_all.sh natural", dict(SEEDS=" ", NT=NT))
    add("length", ["build_trex2"], ["results/length_check.json"], "bash run_acl.sh length")
    add("link", ["build_trex2"], [f"data/{NT}_links.json"],
        f"python kg/export_texts.py --data data --dataset {NT} --out data/{NT}_texts.json && refined_env/bin/python "
        f"kg/link_entities.py --texts data/{NT}_texts.json --out data/{NT}_links.json "
        f"--data_dir \"${{REFINED_DIR:-$PWD/refined_cache}}\" --no_download")

    # CounterFact: our six arms; SparseCL
    for s in S:
        for a in ARMS:
            add(f"cf2_{a}_s{s}", ["build_cf2"], [last("kg/runs_cf2", a, s, "explain.json")], "bash run_all.sh ours",
                dict(SEEDS=str(s), ARMS=a))
    for ds, b in ((CF, "build_cf2"), (NT, "build_trex2")):
        for s in S:
            add(f"sparsecl_{ds}_s{s}", [b], [SCL.format(ds=ds, s=s)],
                f"cd sparsecl_repo && ../sparsecl_env/bin/python train.py --model_name our_bge --model_name_or_path {BGE} "
                f"--train_file data/{ds}_train_gpt4_final.csv --eval_file data/{ds}_dev_gpt4_final.csv "
                f"--output_dir results/{ds}-bge-sparsity-s{s} --gradient_checkpointing True --num_train_epochs 3 "
                f"--per_device_train_batch_size 64 --per_device_eval_batch_size 64 --gradient_accumulation_steps 1 "
                f"--learning_rate 2e-5 --max_seq_length 128 --pad_to_max_length True --pooler_type avg "
                f"--overwrite_output_dir --temp 0.02 --loss_type sparsity --dataloader_drop_last True --do_train --do_eval "
                f"--fp16 --seed {s}")
    add("sparsecl_test", every(f"sparsecl_{CF}"), [f"results/sparsecl_cf2_emb_s{s}.npz" for s in S] + ["results/diagnose_sparsecl_cf2.json"],
        "bash run_all.sh sparsecl", lock="sparsecl")
    add("sparsecl_dev_alpha", every(f"sparsecl_{CF}") + every(f"sparsecl_{NT}"),
        [f"results/sparsecl_{ds}_emb_s{s}_{x}.npz" for ds in (CF, NT) for s in S for x in ("dev", "test")]
        + [f"results/linked_gate_{CF}_sparsecl_s{s}.json" for s in S], "bash run_acl.sh sparsecl", lock="sparsecl")

    # entity binding with gold subjects, alpha sweep, E5 at the high alpha
    add("entity", [f"cf2_{a}_s{s}" for a in ARMS for s in S] + ["sparsecl_test"],
        [last("kg/runs_cf2", a, s, "entity_gate.json") for a in ARMS for s in S]
        + ["results/entity_gate_cosine.json", "results/alpha_sweep_cf2.md", "results/entity_gate_cf2.md"], "bash run_all.sh entity")

    # T-REx: CounterFact models zero-shot, models trained on T-REx, 128 tokens; ablation on CounterFact
    for s in S:
        add(f"trex2_s{s}", ["build_trex2"] + [f"cf2_{a}_s{s}" for a in ARMS],
            [last("kg/runs_cf2", a, s, f"explain_{NT}.json") for a in ARMS] + [last(f"kg/runs_{NT}", a, s, "explain.json") for a in NARMS],
            "bash run_all.sh natural", dict(SEEDS=str(s), NT=NT), lock=f"natural_s{s}")   # run_all.sh names its job files alike for trex2 and trex3
        add(f"ablation_s{s}", ["build_cf2"], [last("kg/runs_abl", a, s, "linked_gate.json") for a in ABL],
            "bash run_acl.sh ablation", dict(SEEDS=str(s)))
        add(f"len128_s{s}", ["build_trex2"], [last(f"kg/runs_{NT}_len128", a, s, "explain.json") for a in NARMS],
            "bash run_acl.sh long", dict(SEEDS=str(s)))

    # entity binding with the linker's entities
    add("linked_gates", ["link", "sparsecl_dev_alpha"] + every("trex2") + every("len128"),
        [f"results/linker_stats_{NT}.json"] + [f"results/linked_gate_{NT}_sparsecl_s{s}.json" for s in S]
        + [last(b, a, s, f) for b, f in ((f"kg/runs_{NT}", "linked_gate.json"), ("kg/runs_cf2", f"linked_gate_{NT}.json"),
                                         (f"kg/runs_{NT}_len128", "linked_gate.json")) for a in NARMS for s in S],
        "bash run_acl.sh gates")

    # ------------ appendix
    for s in S:
        add(f"subject_gate_s{s}", ["entity"], [last("kg/runs_cf2", a, s, "explain.json") for a in BOUND],
            "bash run_all.sh bound", dict(SEEDS=str(s)), lock="bound", extra=True)
    add("subject_gate_entity", ["entity"] + every("subject_gate"), [last("kg/runs_cf2", a, s, "entity_gate.json") for a in BOUND for s in S],
        "bash run_all.sh entity", extra=True)
    add("build_trex3", ["build_cf2"], ["data/trex3_labels.json", "results/cosine_trex3.json", "results/entity_gate_cosine_trex3.json"],
        "bash run_all.sh natural", dict(SEEDS=" ", NT="trex3"), extra=True)
    for s in S:
        add(f"trex3_s{s}", ["build_trex3"] + [f"cf2_{a}_s{s}" for a in ARMS],
            [last("kg/runs_cf2", a, s, "explain_trex3.json") for a in ARMS] + [last("kg/runs_trex3", a, s, "explain.json") for a in NARMS],
            "bash run_all.sh natural", dict(SEEDS=str(s), NT="trex3"), lock=f"natural_s{s}", extra=True)
    add("build_round1", [], ["data/counterfact_labels.json", "results/cosine.json"],
        "{ [ -f data/counterfact_labels.json ] || python build_counterfact.py --raw data/raw/counterfact.json --out data --name counterfact "
        "--relations all --clean v1; } && python check_benchmark.py --data data --dataset counterfact && python kg/evaluate.py "
        f"--data data --dataset counterfact --cosine_only --cos_model {BGE} --out results/cosine.json", extra=True)
    for a, f in (("prop", "--commit_loss 1"), ("free", "--commit_loss 0 --floor 0.2"), ("shuffled", "--commit_loss 1 --shuffle_labels")):
        for s in S:
            R = f"kg/runs/{a}_s{s}/last"
            c = f"--data data --dataset counterfact --cos_model {BGE}"
            add(f"round1_{a}_s{s}", ["build_round1"], [f"{R}/model.pt", f"{R}/explain.json"],
                f"{{ [ -f {R}/model.pt ] || python kg/train.py {c} --out kg/runs/{a}_s{s} --seed {s} --backbone {BGE} --value_dim 8 "
                f"--grad_ckpt $TRAIN_EXTRA {f}; }} && python kg/evaluate.py {c} --model {R} --out {R}/eval.json "
                + (f"&& python kg/evaluate.py {c} --model {R} --variants hard,oracle --out {R}/eval_diag.json " if a == "prop" else "")
                + f"&& python kg/explain.py {c} --model {R} --seed {s} && {{ python make_table.py --out results/table.md > /dev/null || true; }}", extra=True)
    return T


# ---------------------------------------------------------------- state
def read_state():
    st = {}
    for f in os.listdir(STATES) if os.path.isdir(STATES) else []:
        if f.endswith(".json"):
            try:
                st[f[:-5]] = json.load(open(f"{STATES}/{f}"))
            except (OSError, ValueError):
                pass
    return st


def note(name, **x):
    os.makedirs(STATES, exist_ok=True)
    tmp = f"{STATES}/{name}.tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(x, f)
    os.replace(tmp, f"{STATES}/{name}.json")


def is_done(t, st):
    return st.get(t["name"], {}).get("status") == "done" and all(os.path.exists(f) for f in t["out"])


def succeeded(t, rc):
    log = open(f"{LOGS}/{t['name']}.out", errors="replace").read()
    # run_all.sh ends with status 1 when an optional table is absent, so 1 alone is no failure for it
    return (rc == 0 or (rc == 1 and "run_all.sh" in t["cmd"])) and not (".sh" in t["cmd"] and "FAILED" in log) \
        and all(os.path.exists(f) for f in t["out"])


def benchmark_check(name):
    for ds in {"build_cf2": [CF], "build_trex2": [NT]}.get(name, []):
        msg = compare(ds)
        print("         benchmark check:", msg, flush=True)
        open(f"{LOGS}/benchmark_check.txt", "a").write(msg + "\n")


def hours(sec):
    return f"{int(sec // 3600)}h{int(sec % 3600 // 60):02d}m"


# ---------------------------------------------------------------- setup and check
def sh(cmd):
    print("+", cmd, flush=True)
    subprocess.run(["bash", "-c", "set -euo pipefail; " + cmd], check=True, env=environment({}))


def usable(path):
    """can this folder be written, or created?"""
    path = os.path.abspath(os.path.expanduser(path))
    while not os.path.exists(path):
        path = os.path.dirname(path)
    return os.path.isdir(path) and os.access(path, os.W_OK)


def environment(extra):
    e = dict(os.environ)
    # all downloaded models go to hf_cache/ in this folder, whatever the shell says (old cluster paths)
    for k in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "TRANSFORMERS_CACHE", "PYTORCH_TRANSFORMERS_CACHE",
              "PYTORCH_PRETRAINED_BERT_CACHE", "HF_DATASETS_CACHE", "HF_MODULES_CACHE", "HF_ASSETS_CACHE", "HF_XET_CACHE",
              "SENTENCE_TRANSFORMERS_HOME"):
        e.pop(k, None)
    e["HF_HOME"] = os.path.join(os.getcwd(), "hf_cache")
    for k in ("UV_CACHE_DIR", "UV_PYTHON_INSTALL_DIR", "XDG_CACHE_HOME", "XDG_DATA_HOME", "PIP_CACHE_DIR", "TORCH_HOME",
              "REFINED_DIR", "MPLCONFIGDIR", "TMPDIR"):
        if e.get(k) and not usable(e[k]):
            del e[k]
    for k in ("SEEDS", "ARMS", "NT", "MEM"):       # settings of the shell must not leak into the tasks
        e.pop(k, None)
    e["PATH"] = os.path.dirname(os.path.abspath(sys.executable)) + os.pathsep + e["PATH"]
    if not SLURM:
        e["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"      # the numbering of nvidia-smi
    e.update(LOCAL="1", TRAIN_EXTRA=os.environ.get("TRAIN_EXTRA", ""), **extra)
    return e


NEEDED = ("torch", "transformers", "datasets", "numpy", "scipy", "sentencepiece", "sacremoses")


def missing_modules():
    from importlib.util import find_spec
    return [m for m in NEEDED if find_spec(m) is None]


def setup():
    if missing_modules():
        sys.exit("missing in this Python environment: " + " ".join(missing_modules())
                 + "\n  pip install " + " ".join(missing_modules()))
    if not shutil.which("uv", path=environment({})["PATH"]):
        sys.exit("uv is missing: pip install uv")
    sh("bash setup.sh")
    sh("python download.py --out data/raw/counterfact.json --lama")
    sh("bash run_acl.sh setup")
    print("\nsetup finished. Next:  python rerun_all.py check")


GPU_TEST = ("import torch; x = torch.randn(256, 256, device='cuda'); (x @ x).sum().item(); "
            "print(torch.__version__, torch.cuda.get_device_name(0))")


PYTHONS = (("main environment", sys.executable), ("SparseCL's environment", "sparsecl_env/bin/python"),
           ("the linker's environment", "refined_env/bin/python"))


def gpu_test(item, env):
    for name, py in PYTHONS:
        if not os.path.exists(py):
            item(False, f"{name} exists", "python rerun_all.py setup")
            continue
        r = subprocess.run([py, "-W", "ignore", "-c", GPU_TEST], capture_output=True, text=True, env=environment(env))
        out = (r.stdout.strip().splitlines() or r.stderr.strip().splitlines() or ["no output"])[-1]
        item(r.returncode == 0, f"{name} computes on the GPU: {out}",
             "its PyTorch does not fit this GPU or driver; send this line to Claude")


def check():
    bad = []

    def item(ok, what, fix=""):
        print(("ok       " if ok else "PROBLEM  ") + what + ("" if ok or not fix else f"\n         -> {fix}"), flush=True)
        if not ok:
            bad.append(what)
    m = missing_modules()
    item(not m, "Python packages" + (": missing " + " ".join(m) if m else ""), "pip install " + " ".join(m))
    item(os.path.exists("data/raw/counterfact.json"), "CounterFact downloaded", "python rerun_all.py setup")
    item(os.path.isdir("data/raw/lama"), "T-REx downloaded", "python rerun_all.py setup")
    item(os.path.exists("sparsecl_repo/test_qf.py"), "SparseCL's code", "python rerun_all.py setup")
    if SLURM:
        for name, py in PYTHONS[1:]:
            item(os.path.exists(py), f"{name} exists", "python rerun_all.py setup")
        print("         (whether they fit the GPUs is tested by the first job, gpu_test)")
    elif os.environ.get("RERUN_TEST") != "1":
        gpu_test(item, dict(CUDA_VISIBLE_DEVICES=gpus()[0]) if gpus() else {})
    free = shutil.disk_usage(".").free / 1e9
    print(("ok       " if free > 100 else "WARNING  ") + f"disk space: {free:.0f} GB free (a full run writes very roughly 60 GB of models)")
    if not SLURM and os.environ.get("RERUN_TEST") != "1":
        item(bool(gpus()), "GPUs to use: " + (",".join(gpus()) or "none idle"), "choose them yourself, e.g.  GPUS=0,1 python rerun_all.py run")
    return not bad


@functools.lru_cache(None)
def gpus():
    if os.environ.get("GPUS"):
        return [g for g in re.split(r"[ ,]+", os.environ["GPUS"]) if g]
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    except OSError:
        return []
    rows = [x.split(",") for x in out.strip().splitlines() if x.count(",") == 1]
    return [i.strip() for i, used in rows if used.strip().isdigit() and int(used) < 2000]     # idle ones only


def selected():
    return [t for t in tasks() if not (t["extra"] and os.environ.get("ONLY") == "core")]


# ---------------------------------------------------------------- compare the rebuilt benchmarks with November's
def old_stats(ds):
    if ds == CF:                                   # printed in the logs of round 2
        try:
            txt = open("round2_results.txt").read().split("===== data/counterfact2_stats.json", 1)[1]
            return json.JSONDecoder().raw_decode(txt.strip())[0]
        except (OSError, IndexError, ValueError):
            return None
    try:
        return json.load(open(f"{OLD}/{ds}_stats.json"))
    except (OSError, ValueError):
        return None


def compare(ds):
    old, new = old_stats(ds), json.load(open(f"data/{ds}_stats.json"))
    if not old:
        return f"{ds}: no statistics from November to compare with"
    n = lambda st: {s: st["splits"][s]["pairs"] for s in ("train", "dev", "test")}
    msg = f"{ds}: pairs per split {n(new)}, November {n(old)}: " + ("SAME" if n(new) == n(old) else "DIFFERENT")
    msg += "; pairs per property: " + ("SAME" if new.get("relation_counts") == old.get("relation_counts") else "DIFFERENT")
    a, b = old.get("examples") or [], new.get("examples") or []
    if a and b and isinstance(a[0], dict):
        msg += f"; {sum(x in b for x in a)} of {len(a)} stored example records are identical"
    return msg


# ---------------------------------------------------------------- run
def backup():
    if os.path.isdir(OLD):
        return
    os.makedirs(OLD)
    keep = [f"results/{f}" for f in os.listdir("results") if f.endswith((".md", ".json"))] if os.path.isdir("results") else []
    keep += [f"data/{f}" for f in os.listdir("data") if f.endswith("_stats.json")] if os.path.isdir("data") else []
    for f in keep:
        shutil.copy2(f, OLD)
    print(f"copied {len(keep)} result files of November to {OLD}/")


def set_aside():
    """before the first run: results that are still here from November would make run_all.sh skip those
    steps, so they are moved (not deleted) to before_rerun/. Benchmarks that are still here are kept."""
    if os.path.isdir(STATES):
        return
    found = [f"kg/{d}" for d in os.listdir("kg") if d == "runs" or d.startswith("runs_")]
    found += [f"results/{f}" for f in os.listdir("results") if f.endswith((".json", ".npz"))] if os.path.isdir("results") else []
    for d in ("sparsecl_repo/results", "sparsecl_repo/test_results"):
        found += [f"{d}/{f}" for f in os.listdir(d)] if os.path.isdir(d) else []
    for f in found:
        os.makedirs(os.path.dirname(f"before_rerun/{f}"), exist_ok=True)
        shutil.move(f, f"before_rerun/{f}")
    if found:
        print(f"moved {len(found)} results of earlier runs to before_rerun/, so that nothing old is reused")
    kept = [d for d in (CF, NT, "trex3", "counterfact") if os.path.exists(f"data/{d}_labels.json")]
    if kept:
        print("benchmarks that are still here are used as they are: " + ", ".join(kept))
    os.makedirs(STATES)


def run():
    if SLURM:
        return submit_all()
    os.makedirs(LOGS, exist_ok=True)
    guard = open(f"{LOGS}/lock", "w")
    try:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        sys.exit("rerun_all.py is already running in this folder (python rerun_all.py status)")
    if not check():
        sys.exit("\nfix the problems above first")
    backup()
    set_aside()
    st = read_state()
    T, slots, running, tries = selected(), [[g, None] for g in gpus() or [""]], {}, {}
    T.sort(key=lambda t: t["extra"])                # stable: core first

    def stop(*_):
        for p, _, _, _ in running.values():
            try:
                os.killpg(p.pid, signal.SIGTERM)
            except OSError:
                pass
        for n in running:
            note(n, status="stopped")
        print("\nstopped; the same command continues from here", flush=True)
        os._exit(130)
    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGHUP, stop)

    done = {t["name"] for t in T if is_done(t, st)}
    failed = set()
    print(f"{len(done)} of {len(T)} tasks already finished", flush=True)
    while True:
        # finished tasks
        for name, (p, t, t0, i) in list(running.items()):
            rc = p.poll()
            if rc is None:
                continue
            del running[name]
            slots[i][1] = None
            ok = succeeded(t, rc)
            note(name, status="done" if ok else "failed", seconds=round(time.time() - t0), gpu=slots[i][0], exit=rc)
            stamp = time.strftime("%d %b %H:%M")
            if ok:
                done.add(name)
                print(f"{stamp}  done    {name}  ({hours(time.time() - t0)}; {len(done)}/{len(T)})", flush=True)
                benchmark_check(name)
            elif tries[name] < 2:
                print(f"{stamp}  failed  {name}  (exit {rc}), trying once more", flush=True)
                shutil.copy(f"{LOGS}/{name}.out", f"{LOGS}/{name}.first_try.out")
            else:
                failed.add(name)
                print(f"{stamp}  FAILED  {name}  twice: tail -40 {LOGS}/{name}.out", flush=True)
        # new tasks
        locks = {t["lock"] for _, t, _, _ in running.values() if t["lock"]}
        for i, (g, busy) in enumerate(slots):
            if busy:
                continue
            for t in T:
                n = t["name"]
                if n in done or n in failed or n in running or (t["lock"] and t["lock"] in locks) or not set(t["needs"]) <= done:
                    continue
                tries[n] = tries.get(n, 0) + 1
                env = environment(dict(t["env"], **({"CUDA_VISIBLE_DEVICES": g} if g else {})))
                f = open(f"{LOGS}/{n}.out", "w")
                p = subprocess.Popen(["bash", "-c", "set -euo pipefail; " + t["cmd"]], stdout=f, stderr=subprocess.STDOUT,
                                     env=env, start_new_session=True)
                f.close()
                running[n] = (p, t, time.time(), i)
                slots[i][1] = n
                note(n, status="running", started=time.time(), gpu=g)
                if t["lock"]:
                    locks.add(t["lock"])
                print(f"{time.strftime('%d %b %H:%M')}  start   {n}" + (f"  on GPU {g}" if g else ""), flush=True)
                break
        if not running:
            break
        time.sleep(float(os.environ.get("POLL", 5)))
    left = [t["name"] for t in T if t["name"] not in done]
    collect()
    if left:
        sys.exit(f"\n{len(left)} tasks are not finished. Failed: {', '.join(sorted(failed))}; the others wait for them. "
                 "After fixing the cause, run the same command again.")
    print("\nall experiments finished")


# ---------------------------------------------------------------- SLURM: one job per task
def queue():
    """ids of my jobs that are waiting or running -> state"""
    r = subprocess.run(["squeue", "-h", "-u", str(os.getuid()), "-o", "%i %T"], capture_output=True, text=True)
    if r.returncode:
        sys.exit("squeue does not answer, so I cannot tell which jobs are still in the queue; try again later\n" + r.stderr)
    return dict(x.split()[:2] for x in r.stdout.splitlines() if len(x.split()) > 1)


def sbatch(name, args, ok_after=(), any_after=()):
    dep = ["afterok:" + ":".join(ok_after)] if ok_after else []
    dep += ["afterany:" + ":".join(any_after)] if any_after else []
    f = f"{LOGS}/jobs/{name}.sh"
    open(f, "w").write(f"#!/usr/bin/env bash\ncd {shlex.quote(os.getcwd())}\n"
                       f"exec {shlex.quote(sys.executable)} rerun_all.py {args}\n")
    cmd = ["sbatch", "--parsable", "--nodes=1", "--ntasks=1", f"--job-name=slotify_{name}", "--kill-on-invalid-dep=yes",
           f"--output={LOGS}/slurm/{name}-%j.out", f"--time={os.environ.get('TIME', '12:00:00')}",
           f"--cpus-per-task={os.environ.get('CPUS', '8')}"]
    cmd += [f"--mem={os.environ['MEM']}"] if os.environ.get("MEM") else []
    cmd += shlex.split(os.environ.get("GPU", "--gpus-per-node=1"))
    cmd += ["--dependency=" + ",".join(dep)] if dep else []
    r = subprocess.run(cmd + [f], capture_output=True, text=True)
    if r.returncode:
        sys.exit(f"sbatch refused {name}: {r.stderr.strip()}\n  command: {' '.join(cmd + [f])}\n"
                 "Jobs submitted before this one stay in the queue. After fixing the cause, run the same command again.")
    return r.stdout.strip().splitlines()[-1].split(";")[0]


def submit_all():
    if not check():
        sys.exit("\nfix the problems above first")
    for d in (f"{LOGS}/jobs", f"{LOGS}/slurm"):
        os.makedirs(d, exist_ok=True)
    backup()
    set_aside()
    st, q, T = read_state(), queue(), selected()
    T.sort(key=lambda t: t["extra"])
    done = {t["name"] for t in T if is_done(t, st)}
    ids = {t["name"]: st[t["name"]]["job"] for t in T
           if t["name"] not in done and st.get(t["name"], {}).get("job") in q}      # still in the queue: leave them
    kept = len(ids)
    locks = {}
    for t in T:
        if t["lock"] and t["name"] in ids:
            locks.setdefault(t["lock"], []).append(ids[t["name"]])
    todo = [t for t in T if t["name"] not in done and t["name"] not in ids]
    print(f"{len(done)} of {len(T)} tasks already finished, {kept} in the queue, {len(todo)} to submit", flush=True)
    if not todo:
        return
    first = sbatch("gpu_test", "gpu_test")
    for t in todo:
        need = [ids[n] for n in t["needs"] if n in ids]
        ids[t["name"]] = sbatch(t["name"], "task " + t["name"], ok_after=need or [first], any_after=locks.get(t["lock"], []))
        note(t["name"], status="queued", job=ids[t["name"]])
        if t["lock"]:
            locks.setdefault(t["lock"], []).append(ids[t["name"]])
    last_job = sbatch("collect", "collect", any_after=[ids[t["name"]] for t in T if t["name"] in ids])
    print(f"submitted {len(todo)} jobs. Progress: python rerun_all.py status\n"
          f"When job {last_job} (collect) has finished, shared_results/ is ready to commit.")


def one_task(name):
    """inside a SLURM job: one task, tried twice"""
    t, job = {t["name"]: t for t in tasks()}[name], os.environ.get("SLURM_JOB_ID", "")
    for k in (1, 2):
        t0 = time.time()
        note(name, status="running", started=t0, job=job, node=os.uname().nodename)
        with open(f"{LOGS}/{name}.out", "w") as f:
            rc = subprocess.run(["bash", "-c", "set -euo pipefail; " + t["cmd"]], stdout=f, stderr=subprocess.STDOUT,
                                env=environment(t["env"])).returncode
        ok = succeeded(t, rc)
        print(f"{name}: attempt {k}, exit {rc}, {'done' if ok else 'failed'} after {hours(time.time() - t0)}", flush=True)
        if ok:
            note(name, status="done", seconds=round(time.time() - t0), job=job, exit=rc)
            return benchmark_check(name)
        shutil.copy(f"{LOGS}/{name}.out", f"{LOGS}/{name}.try{k}.out")
    note(name, status="failed", job=job, exit=rc)
    sys.exit(f"{name} failed twice: tail -40 {LOGS}/{name}.out")


def gpu_job():
    bad = []

    def item(ok, what, fix=""):
        print(("ok       " if ok else "PROBLEM  ") + what, flush=True)
        if not ok:
            bad.append(what)
    if os.environ.get("RERUN_TEST") != "1":
        gpu_test(item, {})
    note("gpu_test", status="failed" if bad else "done", problems=bad, job=os.environ.get("SLURM_JOB_ID", ""))
    sys.exit(1 if bad else 0)


def status_slurm():
    st, q, T = read_state(), queue(), selected()
    print(f"{sum(is_done(t, st) for t in T)} of {len(T)} tasks finished")
    for x in st.get("gpu_test", {}).get("problems", []):
        print("  PROBLEM  " + x + "\n           -> no job can start; send this line to Claude")
    again = False
    for t in T:
        n, x = t["name"], st.get(t["name"], {})
        s, live = x.get("status"), x.get("job") in q
        if is_done(t, st):
            print(f"  done     {n}  {hours(x.get('seconds', 0))}")
        elif live:
            print(f"  {'running' if q[x['job']] == 'RUNNING' else 'queued '}  {n}  job {x['job']}"
                  + (f"  since {hours(time.time() - x['started'])}" if s == "running" else ""))
        elif s == "failed":
            again = True
            print(f"  FAILED   {n}  -> tail -40 {LOGS}/{n}.out")
        elif s == "running":                 # the job is gone without a verdict: time limit, memory, node failure
            again = True
            print(f"  KILLED   {n}  -> sacct -j {x['job']}; tail {LOGS}/slurm/{n}-{x['job']}.out")
        else:
            again = True
            print(f"  not in the queue  {n}")
    if again:
        print("to submit what is missing:  python rerun_all.py run")


def status():
    if SLURM:
        return status_slurm()
    st, T = read_state(), selected()
    live = False
    try:
        with open(f"{LOGS}/lock") as g:
            try:
                fcntl.flock(g, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                live = True
    except OSError:
        pass
    done = [t for t in T if is_done(t, st)]
    print(f"{len(done)} of {len(T)} tasks finished; rerun_all.py is {'running' if live else 'NOT running'}")
    for t in T:
        x = st.get(t["name"], {})
        s = x.get("status", "waiting")
        if s == "done" and t in done:
            print(f"  done     {t['name']}  {hours(x.get('seconds', 0))}")
        elif s == "running" and live:
            print(f"  running  {t['name']}  GPU {x.get('gpu', '')}  since {hours(time.time() - x.get('started', time.time()))}")
        elif s == "failed":
            print(f"  FAILED   {t['name']}  -> tail -40 {LOGS}/{t['name']}.out")
        else:
            print(f"  waiting  {t['name']}")


def collect():
    r = subprocess.run(["bash", "run_acl.sh", "collect"], env=environment({}), capture_output=True, text=True)
    if r.returncode:
        print("collect failed:", (r.stdout + r.stderr)[-800:])
        return
    O = "shared_results"
    os.makedirs(f"{O}/rerun_logs", exist_ok=True)
    for f in os.listdir(LOGS) if os.path.isdir(LOGS) else []:
        if f.endswith((".json", ".txt")):
            shutil.copy2(f"{LOGS}/{f}", f"{O}/rerun_logs/{f}")
        elif f == "state":
            json.dump(read_state(), open(f"{O}/rerun_logs/state.json", "w"), indent=1)
        elif f.endswith(".out"):
            open(f"{O}/rerun_logs/{f}", "w").write("\n".join(open(f"{LOGS}/{f}", errors="replace").read().splitlines()[-60:]) + "\n")
    # the benchmarks and the linker's output, so that they are never lost again (a few MB)
    with tarfile.open(f"{O}/benchmarks.tar.gz", "w:gz") as z:
        for f in sorted(os.listdir("data")):
            if f.startswith((CF, NT, "trex3", "counterfact_")) and os.path.isfile(f"data/{f}") and not f.endswith(".partial.jsonl"):
                z.add(f"data/{f}")
    size = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(O) for f in fs) / 1e6
    print(f"{O}/ is ready ({size:.0f} MB). To send it:\n"
          f"  git add -f {O} && git commit -m 'Rerun results' && git push")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) == 2 else ""
    if len(sys.argv) == 3 and sys.argv[1] == "task":
        one_task(sys.argv[2])
        sys.exit(0)
    if mode == "gpu_test":
        gpu_job()
    if mode == "check":
        sys.exit(0 if check() else 1)
    fn = dict(setup=setup, run=run, status=status, collect=collect).get(mode)
    if not fn:
        sys.exit(__doc__)
    fn()
