from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import networkx as nx
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

ROOT = Path(__file__).resolve().parent
SCENARIOS = ("stable", "churn", "shock")
METHODS = ("Ping-pong", "Kademlia")


CONFIG = {'nodes': 1450,
 'failure_fraction': 0.04,
 'queries': 15650,
 'seeds': [15, 115, 215],
 'window_s': 10,
 'windows': 60,
 'churn_start': 10,
 'churn_end': 50,
 'shock_start': 30,
 'shock_end': 37,
 'degree': 6,
 'ttl': 6,
 'bucket_size': 8,
 'alpha': 3,
 'link_ms': 12,
 'rpc_timeout_ms': 60,
 'deadline_ms': 180,
 'recovery_margin_pp': 1.0,
 'recovery_windows': 3}


def read_config():
    return CONFIG.copy()


def topology(cfg, seed):
    n = cfg["nodes"]
    graph = nx.random_regular_graph(cfg["degree"], n, seed=seed)
    if not nx.is_connected(graph):
        raise ValueError("Disconnected graph. Change the seed.")
    neighbors = np.array([sorted(graph[i]) for i in range(n)], dtype=np.int32)
    rng = np.random.default_rng(seed)
    ids = rng.integers(0, 2**32, n, dtype=np.int64)
    if len(set(ids)) != n:
        raise ValueError("Duplicate node IDs. Change the seed.")
    buckets = []
    for i, identifier in enumerate(ids):
        distances = ids ^ identifier
        groups = np.floor(np.log2(np.maximum(1, distances))).astype(int)
        contacts = []
        for group in np.unique(groups):
            members = np.flatnonzero((groups == group) & (distances != 0))
            size = min(cfg["bucket_size"], len(members))
            contacts.extend(rng.choice(members, size, replace=False))
        buckets.append(np.asarray(contacts, dtype=np.int32))
    width = max(map(len, buckets))
    directory = np.full((n, width), n, dtype=np.int32)
    for i, contacts in enumerate(buckets):
        directory[i, :len(contacts)] = contacts
    return neighbors, ids, directory


def availability(cfg, seed, scenario):
    n = cfg["nodes"]
    up = np.ones((cfg["windows"], n), dtype=bool)
    failed = round(cfg["failure_fraction"] * n)
    rng = np.random.default_rng(seed + 5000)
    if scenario == "shock":
        affected = rng.choice(n, failed, replace=False)
        up[cfg["shock_start"]:cfg["shock_end"], affected] = False
    elif scenario == "churn":
        offline = rng.choice(n, failed, replace=False)
        for t in range(cfg["churn_start"], cfg["churn_end"]):
            up[t, offline] = False
            count = failed // 2
            incoming = rng.choice(np.flatnonzero(up[t]), count, replace=False)
            offline = np.concatenate((offline[count:], incoming))
    elif scenario != "stable":
        raise ValueError(scenario)
    return up


def routing_state(directory, known, active, refresh):
    # The last index is padding, never a contact.
    valid = np.append(known, False)[directory]
    sizes = valid.sum(axis=1)
    traffic = 0
    if refresh:
        probes = (directory[active] != len(active)).sum()
        replies = sizes[active].sum()
        traffic = int(probes + replies)
    return valid, sizes, traffic


def flood(neighbors, valid, active, known, sources, targets, cfg):
    """One row per query. A node forwards only the first copy, except to its parent."""
    n = len(active)
    senders, columns = np.nonzero(valid & active[:, None])
    receivers = neighbors[senders, columns]
    reachable = active[receivers]
    edges = csr_matrix((np.ones(reachable.sum(), dtype=np.int16),
                        (receivers[reachable], senders[reachable])), shape=(n, n))
    index = np.arange(len(sources))
    frontier = np.zeros((len(index), n), dtype=bool)
    frontier[index, sources] = True
    seen = frontier.copy()
    hops = np.full(len(index), -1, dtype=int)
    messages = np.zeros(len(index), dtype=int)
    degree = valid.sum(axis=1)
    for depth in range(1, cfg["ttl"] + 1):
        # Even a failed delivery counts as a transmission. Replies cannot cancel the flood.
        messages += frontier @ (degree - int(depth > 1))
        if depth == 2:
            # A recently returned origin may be missing from its neighbors' tables.
            messages += (~known[sources]) * frontier.sum(axis=1)
        frontier = (edges @ frontier.T).T > 0
        frontier &= ~seen
        seen |= frontier
        hops[frontier[index, targets]] = depth
    latency = 2 * cfg["link_ms"] * hops
    success = (hops > 0) & (latency <= cfg["deadline_ms"])
    messages += np.maximum(hops, 0)
    return success, hops, latency, messages


def lookup(start, target, ids, contacts, active, cfg):
    key = ids[target]
    k = cfg["bucket_size"]
    elapsed = messages = rounds = 0
    queried = {start}
    candidates = set(contacts[start])
    while candidates:
        wave = sorted(candidates, key=lambda x: ids[x] ^ key)[:cfg["alpha"]]
        rounds += 1
        queried.update(wave)
        candidates.difference_update(wave)
        responsive = [peer for peer in wave if active[peer]]
        messages += len(wave) + len(responsive)
        if target in responsive:
            elapsed += 2 * cfg["link_ms"]
            return elapsed <= cfg["deadline_ms"], rounds, elapsed, messages
        if len(responsive) < len(wave):
            elapsed += cfg["rpc_timeout_ms"]
        else:
            elapsed += 2 * cfg["link_ms"]
        if elapsed >= cfg["deadline_ms"]:
            break
        for peer in responsive:
            nearest = sorted(contacts[peer], key=lambda x: ids[x] ^ key)[:k]
            candidates.update(nearest)
        candidates.difference_update(queried)
        candidates = set(sorted(candidates, key=lambda x: ids[x] ^ key)[:k])
    return False, rounds, elapsed, messages


def run_scenario(cfg, seed, scenario, network):
    neighbors, node_ids, directory = network
    ids = node_ids.tolist()
    up = availability(cfg, seed, scenario)
    n = cfg["nodes"]
    rng = np.random.default_rng(seed + 1000)
    targets = rng.integers(n, size=cfg["queries"])
    origins = rng.integers(n, size=cfg["queries"])
    fallback = np.random.default_rng(seed + 2000)
    history = []
    stats = []
    for t, indices in enumerate(np.array_split(np.arange(len(targets)), len(up))):
        active = up[t]
        refresh = t % 2 == 0
        if refresh:
            known = active.copy()
        goal = targets[indices]
        source = origins[indices].copy()
        invalid = ~active[source] | (source == goal)
        while invalid.any():
            source[invalid] = fallback.choice(np.flatnonzero(active), invalid.sum())
            invalid = ~active[source] | (source == goal)
        for method, routes in zip(METHODS, (neighbors, directory)):
            valid, sizes, service = routing_state(routes, known, active, refresh)
            if method == METHODS[0]:
                metrics = flood(neighbors, valid, active, known, source, goal, cfg)
            else:
                contacts = [row[mask].tolist() for row, mask in zip(routes, valid)]
                records = [lookup(int(a), int(b), ids, contacts, active, cfg)
                           for a, b in zip(source, goal)]
                metrics = tuple(map(np.asarray, zip(*records)))
            ok, hops, latency, messages = metrics
            assert not np.any(ok & ~active[goal])
            history.append(pd.DataFrame({
                "seed": seed, "scenario": scenario, "method": method,
                "time_s": t * cfg["window_s"], "query": indices,
                "source": source, "target": goal, "target_up": active[goal],
                "success": ok, "hops": np.where(ok, hops, -1),
                "latency_ms": np.where(ok, latency, -1), "messages": messages,
            }))
            stats.append({"seed": seed, "scenario": scenario, "method": method,
                          "time_s": t * cfg["window_s"], "active": int(active.sum()),
                          "state": sizes[active].mean(), "service": service,
                          "overhead": service / active.sum() / cfg["window_s"]})
    return pd.concat(history, ignore_index=True), pd.DataFrame(stats)


def simulate():
    cfg = read_config()
    output = ROOT / "results"
    output.mkdir(exist_ok=True)
    windows = []
    for seed in cfg["seeds"]:
        network = topology(cfg, seed)
        for scenario in SCENARIOS:
            history, stats = run_scenario(cfg, seed, scenario, network)
            target = output / f"{scenario}_{seed}.csv.gz"
            history.to_csv(target, index=False, compression={"method": "gzip", "mtime": 0})
            windows.append(stats)
            print(seed, scenario, history.groupby("method").success.mean().round(4).to_dict(), flush=True)
    pd.concat(windows).to_csv(output / "windows.csv", index=False)


RESULTS = ROOT / "results"
KEYS = ["scenario", "method"]
WINDOW = KEYS + ["seed", "time_s"]


def load_data():
    cfg = read_config()
    queries = pd.concat([pd.read_csv(RESULTS / f"{s}_{seed}.csv.gz")
                         for seed in cfg["seeds"] for s in SCENARIOS], ignore_index=True)
    windows = pd.read_csv(RESULTS / "windows.csv")
    assert queries.groupby(KEYS + ["seed"]).size().eq(cfg["queries"]).all()
    pairs = queries.groupby(["scenario", "seed", "query"])
    assert pairs.size().eq(2).all()
    assert pairs[["source", "target", "target_up"]].nunique().eq(1).all().all()
    assert queries.query("success").latency_ms.between(1, cfg["deadline_ms"]).all()
    return queries, windows


def aggregate(q, w, keys):
    success = q[q.success]
    metrics = success.groupby(keys)[["hops", "latency_ms", "messages"]].agg(["mean", "std"])
    metrics.columns = ["_".join(c) for c in metrics.columns]
    main = q.groupby(keys).agg(total=("success", "size"), hits=("success", "sum"),
                               available=("target_up", "sum"), sent=("messages", "sum"))
    main["success_pct"] = 100 * main.hits / main.total
    main["online_pct"] = 100 * main.hits / main.available
    support = w.groupby(keys).agg(state_mean=("state", "mean"), state_std=("state", "std"),
                                  overhead_mean=("overhead", "mean"), overhead_std=("overhead", "std"),
                                  active=("active", "mean"))
    return main.join(metrics).join(support).reset_index()


def recovery(frame, cfg):
    events = []
    step = cfg["window_s"]
    span = cfg["recovery_windows"]
    for (scenario, method, seed), data in frame.groupby(KEYS + ["seed"]):
        if scenario == "stable":
            continue
        onset = cfg[scenario + "_start"] * step
        end = cfg[scenario + "_end"] * step
        data = data.sort_values("time_s")
        pre = data[data.time_s < onset]
        baseline = 100 * pre.hits.sum() / pre.total.sum()
        threshold = baseline - cfg["recovery_margin_pp"]
        after = data[data.time_s >= onset]
        bad = after[after.success_pct < threshold]
        recovered = onset
        if not bad.empty:
            low = bad.time_s.iloc[0]
            series = after[after.time_s > low].set_index("time_s").success_pct
            meets = series.ge(threshold).rolling(span).sum().eq(span)
            recovered = meets[meets].index.min() - (span - 1) * step
        events.append(dict(scenario=scenario, method=method, seed=seed, onset_s=onset,
                           rejoin_s=end, baseline_pct=baseline, threshold_pct=threshold,
                           recovered_s=recovered, recovery_s=recovered - onset,
                           after_rejoin_s=recovered - end))
    return pd.DataFrame(events)


def analyze():
    cfg = read_config()
    q, w = load_data()
    series = aggregate(q, w, WINDOW)
    rec = recovery(series, cfg)
    summary = aggregate(q, w, KEYS)
    times = rec.groupby(KEYS).recovery_s.agg(["mean", "std"]).add_prefix("recovery_")
    summary = summary.join(times, on=KEYS)
    by_seed = aggregate(q, w, KEYS + ["seed"])
    distribution = q[q.success].groupby(KEYS + ["hops"]).size().rename("count").reset_index()
    distribution["percent"] = 100 * distribution["count"] / distribution.groupby(KEYS)["count"].transform("sum")
    for name, table in [("summary", summary), ("per_seed", by_seed), ("timeline", series),
                        ("recovery", rec), ("hop_distribution", distribution)]:
        table.to_csv(RESULTS / f"{name}.csv", index=False, float_format="%.8f")
    return summary, series, rec, distribution


OUT = ROOT / "figures"
NAMES = ["Стабильная сеть", "Смена узлов", "Массовый отказ"]
COLORS = ["#CF591F", "#007570"]
NAVY = "#132D44"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.spines.left": False, "axes.edgecolor": "#BBCBD0",
                     "axes.titleweight": "bold", "axes.titlecolor": NAVY, "axes.labelcolor": NAVY,
                     "xtick.color": "#43596B", "ytick.color": "#43596B", "axes.axisbelow": True})


def style(ax, cfg, scenario):
    ax.grid(axis="y", color="#DCE5E9", linewidth=.7)
    ax.tick_params(length=0, pad=5)
    step = cfg["window_s"]
    if scenario != "stable":
        ax.axvspan(cfg[scenario+"_start"] * step, cfg[scenario+"_end"] * step,
                   color="#E7EDF2", zorder=-1)
    ax.set_xlim(0, cfg["windows"] * step)
    ax.set_xticks(np.linspace(0, cfg["windows"] * step, 5))


def finish(fig, filename, shaded=True):
    handles = [Line2D([0], [0], color=color, lw=2.5, linestyle=ls, label=name)
               for color, name, ls in zip(COLORS, METHODS, ["-", "--"])]
    if shaded:
        handles.append(matplotlib.patches.Patch(color="#E7EDF2", label="Период отказов"))
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=11)
    fig.savefig(OUT / filename, dpi=185, facecolor="white")
    plt.close(fig)


def history(series, fields, filename):
    cfg = read_config()
    fig, axes = plt.subplots(len(fields), 3, figsize=(12, 2.4 * len(fields) + .55), squeeze=False)
    fig.subplots_adjust(left=.085, right=.97, top=.87, bottom=.10, hspace=.34, wspace=.28)
    for j, (scenario, title) in enumerate(zip(SCENARIOS, NAMES)):
        axes[0,j].set_title(title, pad=13)
        axes[-1,j].set_xlabel("Время, с", labelpad=8)
        for i, (metric, label, scale) in enumerate(fields):
            ax = axes[i,j]
            style(ax, cfg, scenario)
            if j == 0:
                ax.set_ylabel(label, labelpad=9)
            if scale == "log":
                ax.set_yscale("log")
                ax.set_ylim(5, 15000)
                ax.set_yticks([10,100,1000,10000], ["10","100","1 000","10 000"])
                ax.minorticks_off()
            else:
                ax.set_ylim(*scale)
            for color, method, ls in zip(COLORS, METHODS, ["-", "--"]):
                sub = series[(series.scenario == scenario) & (series.method == method)]
                s = sub.groupby("time_s")[metric].mean()
                if metric == "overhead_mean":
                    s = s.groupby(s.index // (2 * cfg["window_s"])).mean()
                    s.index = s.index * 2 * cfg["window_s"]
                ax.step(np.r_[s.index, cfg["windows"] * cfg["window_s"]], np.r_[s.values, s.iloc[-1]],
                        where="post", color=color, ls=ls, lw=2 if method==METHODS[0] else 1.8)
    finish(fig, filename)


def distributions(data):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.75), sharey=True)
    fig.subplots_adjust(top=.74, bottom=.18, left=.075, right=.98, wspace=.14)
    limit = int(data.hops.max())
    for ax, scenario, title in zip(axes, SCENARIOS, NAMES):
        ax.set_title(title, pad=12)
        ax.grid(axis="y", color="#DCE5E9")
        for method, color, shift in zip(METHODS, COLORS, [-.19,.19]):
            group = data[(data.method == method) & (data.scenario == scenario)]
            ax.bar(group.hops + shift, group.percent, width=.37, color=color)
        ax.set_xticks(range(1, limit+1))
        ax.set_xlabel("Число шагов")
    axes[0].set_ylabel("Успешные запросы, %")
    finish(fig, "hops.png", False)


def recovery_plot(series, recovery):
    cfg = read_config()
    fig, axes = plt.subplots(1,2,figsize=(12,4.0))
    fig.subplots_adjust(top=.76, bottom=.18, left=.08, right=.97, wspace=.20)
    for ax, scenario, title in zip(axes, SCENARIOS[1:], NAMES[1:]):
        style(ax, cfg, scenario)
        ax.set_title(title, pad=10)
        ax.set_xlabel("Время, с")
        ax.set_ylim(90, 101.5)
        for method, color, ls in zip(METHODS, COLORS, ["-", "--"]):
            sub = series[(series.scenario == scenario) & (series.method == method)]
            s = sub.groupby("time_s").success_pct.mean()
            ax.step(s.index, s.values, where="post", lw=2, color=color, ls=ls)
        event = recovery[recovery.scenario == scenario]
        ax.axhline(event.threshold_pct.mean(), color="#5F6F7B", lw=1, ls=":")
        onset, end = event.onset_s.mean(), event.recovered_s.mean()
        ax.annotate("", (end,91.6), (onset,91.6), arrowprops={"arrowstyle":"<->","color":NAVY})
        ax.text((onset+end)/2, 92.1, f"{end-onset:.0f} с", ha="center", color=NAVY, weight="bold")
    axes[0].set_ylabel("Успешные запросы, %")
    finish(fig, "recovery.png")


def comparison(summary):
    fig, axes = plt.subplots(4, 2, figsize=(12, 10))
    fig.subplots_adjust(left=.075, right=.985, top=.92, bottom=.05, hspace=.65, wspace=.23)
    metrics = [("hops_mean", "Шаги"), ("latency_ms_mean", "Задержка, мс"),
               ("messages_mean", "Сообщения на поиск"), ("state_mean", "Записи на узел"),
               ("success_pct", "Успех, %"), ("overhead_mean", "Служебные сообщения на узел в секунду"),
               ("recovery_mean", "Восстановление от начала отказа, с"), ("online_pct", "Успех при доступной цели, %")]
    for ax, (field, title) in zip(axes.flat, metrics):
        data = summary.pivot(index="scenario", columns="method", values=field).loc[list(SCENARIOS)].dropna()
        x = np.arange(len(data))
        ax.set_title(title, fontsize=11)
        ax.grid(axis="y", color="#E7EDF2")
        for i, method in enumerate(METHODS):
            bars = ax.bar(x + (i-.5)*.39, data[method], .37, color=COLORS[i])
            ax.bar_label(bars, fmt="%.2f", padding=2, fontsize=9)
        ax.set_xticks(x, [NAMES[SCENARIOS.index(k)] for k in data.index], fontsize=9)
        ax.set_ylim(0, data.max().max()*1.25)
    finish(fig, "comparison.png", False)


def build():
    OUT.mkdir(exist_ok=True)
    summary, series, rec, hist = analyze()
    history(series, [("hops_mean","Шаги", (1.8, 5.4)), ("latency_ms_mean","Задержка, мс", (45,136)),
                     ("messages_mean","Сообщения, лог.", "log")], "lookup.png")
    history(series, [("success_pct","Успех, %", (90,101)), ("state_mean","Записи на узел", (0,86)),
                     ("overhead_mean","Сообщ./(узел·с)", (0,8.5))], "resources.png")
    comparison(summary)
    distributions(hist)
    recovery_plot(series, rec)
    return summary


def main():
    simulate()
    print(build().round(4).to_string(index=False))


if __name__ == "__main__":
    main()
