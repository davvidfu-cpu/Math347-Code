import json
import numpy as np
from tools import run, timeToReach, runAll

N = 200
T = 1.0
best = {
    "gd": {2: 1.6511, 3: 1.2, 4: 0.7429, 5: 0.5122, 6: 0.5292, 8: 0.468, 10: 0.3},
    "ngd": {2: 0.1687, 3: 0.105, 4: 0.0844, 5: 0.0756, 6: 0.0525, 8: 0.0295, 10: 0.027},
}


def scalingJob(name, K, seed):
    useNGD = 1 if name == "ngd" else 0
    data = run(useNGD, N, K, T, best[name][K], 0, 8000, 0, 200 + seed, useNGD, stop=1e-4 * K)
    return name, K, float(timeToReach(data, 1e-4 * K))


jobs = [(name, K, seed) for name in best for K in best[name] for seed in range(6)]
scaling = {"gd": {}, "ngd": {}}
for name, K, t in runAll(scalingJob, jobs):
    scaling[name].setdefault(str(K), []).append(t)
json.dump(scaling, open("scaling.json", "w"))

curves = {"gd": [], "ngd": []}
for name in curves:
    useNGD = 1 if name == "ngd" else 0
    for seed in range(3):
        data = run(useNGD, N, 10, T, best[name][10], 0, 2500, 0, 300 + seed, useNGD, every=2.0)
        curves[name].append(data.tolist())
json.dump(curves, open("curves.json", "w"))

start = 600
rates = {"gd": {2: 1.6511, 3: 1.2}, "ngd": {2: 0.1687, 3: 0.105}}
cs = {"gd": [0.5, 1.0, 2.0, 4.0, 8.0, 11.0, 16.0, 22.0, 32.0, 64.0], "ngd": [0.5, 1.0, 2.0]}


def lateJob(name, K, c, seed):
    useNGD = 1 if name == "ngd" else 0
    data = run(useNGD, N, K, T, rates[name][K], c, 6000, 0.1, 500 + seed, useNGD, every=100.0, start=start)
    return name, K, c, data.tolist()


jobs = [(name, K, c, seed) for K in (2, 3) for name in cs for c in cs[name] for seed in range(8)]
late = {"start": start, "rate": rates, "runs": {}}
for name, K, c, data in runAll(lateJob, jobs):
    late["runs"].setdefault(f"{name} {K} {c}", []).append(data)
json.dump(late, open("late.json", "w"))

for key, group in sorted(late["runs"].items()):
    name, K, c = key.split()
    values = []
    for data in group:
        data = np.array(data)
        shifted = data[:, 0] - start + float(c) / rates[name][int(K)]
        keep = data[:, 0] >= 4000
        values.append(np.mean(shifted[keep] * data[keep, 1] / 0.01))
    print(key, round(np.mean(values), 3))
