"""Copy the small, shareable outputs of every run into a folder for git.

    python3 scripts/collect_results.py DEST

Standard library only (runs with the login node's system python3). Copies
metrics/config files (json, jsonl, yaml, csv; nothing over 20 MB; never
checkpoints, ONNX files, caches or .md files) from $EDGEDIFFUS_RUNS into
DEST/runs/<run>/, the last 400 lines of recent SLURM logs into DEST/logs/, and
the output of `slurm/ed.sh status` into DEST/STATUS.txt.
"""
import os
import shutil
import subprocess
import sys
import time

KEEP_EXT = (".json", ".jsonl", ".yaml", ".yml", ".csv")
MAX_BYTES = 20 * 1024 * 1024
LOG_LINES = 400
LOG_MAX_AGE_DAYS = 30


def copy_runs(runs_root, dest):
    n = 0
    for root, dirs, files in os.walk(runs_root):
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        for name in files:
            if not name.endswith(KEEP_EXT):
                continue
            src = os.path.join(root, name)
            if os.path.getsize(src) > MAX_BYTES:
                continue
            rel = os.path.relpath(src, runs_root)
            dst = os.path.join(dest, "runs", rel)
            if os.path.exists(dst) and os.path.getmtime(dst) >= os.path.getmtime(src):
                continue
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(src, dst)
            n += 1
    return n


def copy_logs(log_dir, dest):
    if not os.path.isdir(log_dir):
        return 0
    out_dir = os.path.join(dest, "logs")
    os.makedirs(out_dir, exist_ok=True)
    cutoff = time.time() - LOG_MAX_AGE_DAYS * 86400
    n = 0
    for name in sorted(os.listdir(log_dir)):
        src = os.path.join(log_dir, name)
        if not (name.endswith(".out") or name.endswith(".err")) or os.path.getmtime(src) < cutoff:
            continue
        with open(src, "r", errors="replace") as f:
            lines = f.readlines()[-LOG_LINES:]
        with open(os.path.join(out_dir, name + ".txt"), "w") as f:
            f.writelines(lines)
        n += 1
    return n


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    dest = sys.argv[1]
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    runs_root = os.environ.get("EDGEDIFFUS_RUNS")
    if not runs_root:
        sys.exit("EDGEDIFFUS_RUNS not set: source setup/env.sh first")
    n_runs = copy_runs(runs_root, dest) if os.path.isdir(runs_root) else 0
    n_logs = copy_logs(os.path.join(repo, "logs"), dest)
    try:
        status = subprocess.check_output(["bash", os.path.join(repo, "slurm", "ed.sh"), "status"],
                                         stderr=subprocess.STDOUT, cwd=repo).decode("utf-8", "replace")
    except Exception as exc:  # status is a convenience only
        status = "status unavailable: %r\n" % (exc,)
    # Rewrite STATUS.txt only when the status itself changed (the time line alone
    # would otherwise make a new commit on every sync).
    path = os.path.join(dest, "STATUS.txt")
    old = ""
    if os.path.isfile(path):
        with open(path, "r") as f:
            old = "".join(f.readlines()[2:])
    if old != status:
        with open(path, "w") as f:
            f.write("updated %s on %s\n\n" % (time.strftime("%Y-%m-%d %H:%M:%S"), os.uname()[1]))
            f.write(status)
    print("collected %d run files, %d logs into %s" % (n_runs, n_logs, dest))


if __name__ == "__main__":
    main()
