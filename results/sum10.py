import json, sys
tag = sys.argv[1]
S = ["search", "cut", "borrow", "borrow_add", "greator", "payg", "payg_rand"]
base = json.load(open(f"exp10_{tag}_search.json"))[-1]["repair"]
print("strategy    trace  unif  dists/q  repair_total  vs_search  insert_total")
for s in S:
    try:
        r = json.load(open(f"exp10_{tag}_{s}.json"))
    except FileNotFoundError:
        continue
    m = lambda k: sum(x[k] for x in r) / len(r)
    print(f"{s:11s} {m('recall_trace'):.3f} {m('recall_uniform'):.3f} {m('query_dists'):6.0f} "
          f"{r[-1]['repair']:12d} {r[-1]['repair'] / base:8.2f}x {r[-1]['insert']:12d}")
