"""Test of a patched annoy wheel (see patch_annoy.py), run by cibuildwheel.

Checks that the build picked by default is the one the processor allows, and
that every build present (portable, and avx2 on x86_64) builds, saves, loads
and searches an index: the query's own item comes first, and every distance
returned is the exact one, computed here in Python.
"""

import json
import os
import platform
import subprocess
import sys
import tempfile

# Runs in a fresh Python with ANNOY_BUILD set; prints BUILD and the results.
CHILD = r"""
import json, math, os, random, tempfile
import annoy

def exact(metric, a, b):
    if metric == "euclidean":
        return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))
    if metric == "manhattan":
        return sum(abs(x - y) for x, y in zip(a, b))
    if metric == "dot":
        return sum(x * y for x, y in zip(a, b))
    cos = sum(x * y for x, y in zip(a, b)) / math.sqrt(
        sum(x * x for x in a) * sum(y * y for y in b)
    )
    return math.sqrt(max(0.0, 2.0 - 2.0 * cos))

rng = random.Random(42)
dim = 128  # as RAPID's SIFT descriptors; > 8 floats, so the AVX code runs
vectors = [[rng.random() for _ in range(dim)] for _ in range(500)]
out = {"build": annoy.BUILD, "errors": []}
for metric in ("euclidean", "angular", "dot", "manhattan"):
    index = annoy.AnnoyIndex(dim, metric)
    for n, v in enumerate(vectors):
        index.add_item(n, v)
    index.build(10)
    path = os.path.join(tempfile.mkdtemp(), "t.ann")
    index.save(path)
    loaded = annoy.AnnoyIndex(dim, metric)
    loaded.load(path)
    ids, dists = loaded.get_nns_by_item(7, 10, include_distances=True)
    if metric != "dot" and ids[0] != 7:
        out["errors"].append("%s: first neighbour %d, not 7" % (metric, ids[0]))
    for i, d in zip(ids, dists):
        want = exact(metric, vectors[7], vectors[i])
        if abs(d - want) > 1e-3 * max(1.0, abs(want)):
            out["errors"].append(
                "%s: item %d distance %r, exact %r" % (metric, i, d, want)
            )
print(json.dumps(out))
"""


def run(build):
    env = dict(os.environ, ANNOY_BUILD=build)
    # From a temporary folder, so that the installed wheel is imported and not
    # the annoy folder of the source tree.
    result = subprocess.run(
        [sys.executable, "-c", CHILD],
        env=env,
        cwd=tempfile.mkdtemp(),
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        sys.exit(f"ANNOY_BUILD={build} failed:\n{result.stderr}")
    return json.loads(result.stdout)


def main():
    x86 = platform.machine().lower() in ("x86_64", "amd64")
    builds = ["portable", "avx2"] if x86 else ["portable"]
    results = {build: run(build) for build in builds}
    for build, result in results.items():
        assert result["build"] == build, (build, result["build"])

    auto = run("auto")["build"]
    # The GitHub runners are x86-64-v3 or newer; aarch64 has only one build.
    expected = "avx2" if x86 else "portable"
    assert auto == expected, f"auto picked {auto}, expected {expected}"

    for build, result in results.items():
        assert not result["errors"], (build, result["errors"])
    print(f"test_annoy: builds {builds} ok, auto picks {auto}")


if __name__ == "__main__":
    main()
