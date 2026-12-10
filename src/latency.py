"""Latency of every system: how fast it answers, measured on validation messages.

    python src/latency.py        # writes results/latency.json and results/latency.md (about 1 minute)

For each system it measures
  load time          seconds to load the saved model and operating point (once, at start-up)
  per-message        milliseconds to route ONE message, as the helpdesk would call it:
                     p50 (typical), p95 and p99 (slow tail) and mean, over 1,000 validation messages
  throughput         messages per second when a batch of all 1,595 validation messages is routed at once
  CLI cold start     seconds for `python src/predict.py "<message>"` end to end (baseline only; includes Python start-up)

Timings use time.perf_counter on this machine's CPU; record the machine with the numbers.
The bank asked for "a command its helpdesk can call with one message": p95 under 50 ms means
a person never notices the wait.
"""
import json
import os
import platform
import statistics
import subprocess
import sys
import time

from settings import RESULTS, ROOT, SPLITS

N_SINGLE = 1000
WARMUP = 20


def read_texts():
    import csv
    with open(SPLITS / "val.csv", newline="", encoding="utf-8") as f:
        return [r["text"] for r in csv.DictReader(f)]


def systems():
    """name -> (load function returning a route(text) and a route_batch(texts))."""
    def keyword():
        import keyword_router as k
        rules = k.load_rules()
        return (lambda t: k.route(t, rules)), (lambda ts: [k.route(t, rules) for t in ts])

    def baseline():
        import baseline as b
        bundle, op = b.load(), b.load_op("baseline_v1")
        def one(t):
            p = b.queue_probs(bundle, [t])[0]
            return b.decide(p, op, b.known_words(bundle, t) > 0)
        def batch(ts):
            ps = b.queue_probs(bundle, ts)
            return [b.decide(p, op, b.known_words(bundle, t) > 0) for p, t in zip(ps, ts)]
        return one, batch

    def neural_factory(own):
        def load():
            import importlib
            import neural as n
            if own:
                import neural_own  # noqa: F401  swaps in our own embedding layer and its files
            else:
                importlib.reload(n)
            from baseline import decide
            net, meta = n.load()
            op = n.load_op("neural_own_v1" if own else "neural_v1")
            def one(t):
                p = n.queue_probs(net, meta, [t])[0]
                return decide(p, op, n.known_words(net, t) > 0)
            def batch(ts):
                ps = n.queue_probs(net, meta, ts)
                return [decide(p, op, n.known_words(net, t) > 0) for p, t in zip(ps, ts)]
            return one, batch
        return load

    return {"keyword": keyword, "baseline": baseline, "neural": neural_factory(False), "neural_own": neural_factory(True)}


def pct(values, q):
    s = sorted(values)
    return s[min(len(s) - 1, int(round(q / 100 * (len(s) - 1))))]


def measure(name, loader, texts):
    t0 = time.perf_counter()
    one, batch = loader()
    load_s = time.perf_counter() - t0
    for t in texts[:WARMUP]:
        one(t)
    ms = []
    for t in texts[:N_SINGLE]:
        s = time.perf_counter()
        one(t)
        ms.append((time.perf_counter() - s) * 1000)
    s = time.perf_counter()
    batch(texts)
    batch_s = time.perf_counter() - s
    return {"load_seconds": round(load_s, 3), "p50_ms": round(pct(ms, 50), 3), "p95_ms": round(pct(ms, 95), 3),
            "p99_ms": round(pct(ms, 99), 3), "mean_ms": round(statistics.mean(ms), 3),
            "throughput_per_second": round(len(texts) / batch_s, 1), "messages_timed": len(ms)}


def cli_cold_start():
    s = time.perf_counter()
    subprocess.run([sys.executable, str(ROOT / "src" / "predict.py"), "There is a payment I did not make"],
                   check=True, capture_output=True)
    return round(time.perf_counter() - s, 2)


def main():
    import torch
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    texts = read_texts()
    out = {"machine": {"platform": platform.platform(), "python": platform.python_version(),
                       "cpu_count": os.cpu_count(), "torch_threads": torch.get_num_threads()}}
    for name, loader in systems().items():
        out[name] = measure(name, loader, texts)
        print(name, out[name])
    out["baseline"]["cli_cold_start_seconds"] = cli_cold_start()
    (RESULTS / "latency.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    lines = ["| System | Load (s) | p50 per message (ms) | p95 (ms) | p99 (ms) | Throughput (messages/s, batch) |",
             "|---|---|---|---|---|---|"]
    for name in ["keyword", "baseline", "neural", "neural_own"]:
        m = out[name]
        lines.append(f"| {name} | {m['load_seconds']:.2f} | {m['p50_ms']:.2f} | {m['p95_ms']:.2f} | {m['p99_ms']:.2f} | {m['throughput_per_second']:,.0f} |")
    lines.append(f"\nCold start of `python src/predict.py` (baseline, includes Python and library start-up): "
                 f"{out['baseline']['cli_cold_start_seconds']} s. Machine: {out['machine']['platform']}, "
                 f"{out['machine']['cpu_count']} CPUs, torch threads {out['machine']['torch_threads']}.")
    (RESULTS / "latency.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
