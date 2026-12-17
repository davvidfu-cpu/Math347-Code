import os
import subprocess
import numpy as np
from concurrent.futures import ThreadPoolExecutor

program = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "c", "sim")


def run(useNGD, N, K, T, rate, c, maxAlpha, noise, seed, warm, every=0.0, stop=0.0, start=-1):
    args = [useNGD, N, K, T, rate, c, maxAlpha, noise, seed, warm, 1e-3, every, stop, start]
    text = subprocess.run([program] + [str(a) for a in args], capture_output=True, text=True).stdout
    rows = [line.split() for line in text.splitlines() if line]
    return np.array(rows, float)


def timeToReach(data, goal):
    spots = np.where(data[:, 1] < goal)[0]
    if len(spots) == 0:
        return np.inf
    return data[spots[0], 0]


def runAll(job, jobs):
    with ThreadPoolExecutor(2) as pool:
        return list(pool.map(lambda j: job(*j), jobs))
