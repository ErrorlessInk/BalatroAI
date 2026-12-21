import json, sys
vm = {}
for line in open(sys.argv[1], encoding="utf-8"):
    r = json.loads(line); vm[r["index_key"]] = r
lap = {}
for line in open(sys.argv[2], encoding="utf-8"):
    r = json.loads(line); lap[r["index_key"]] = r
print("rows", len(vm), len(lap), "same keys", set(vm) == set(lap))
diff_outcome = [k for k in vm if (vm[k]["won"], vm[k]["furthest_cleared"]) != (lap[k]["won"], lap[k]["furthest_cleared"])]
diff_steps = [k for k in vm if vm[k]["steps"] != lap[k]["steps"]]
keys = sorted(set().union(*[set(r) for r in vm.values()]))
field_diff = {}
for k in vm:
    for f in keys:
        if vm[k].get(f) != lap[k].get(f):
            field_diff[f] = field_diff.get(f, 0) + 1
print("games differing in win or blinds:", len(diff_outcome))
print("games differing in number of decisions:", len(diff_steps))
print("fields that differ anywhere (field: games):", field_diff)
print("wins", sum(r["won"] for r in vm.values()), sum(r["won"] for r in lap.values()),
      "blinds", round(sum(r["furthest_cleared"] for r in vm.values()) / len(vm), 4), round(sum(r["furthest_cleared"] for r in lap.values()) / len(lap), 4))
for k in diff_outcome[:8]:
    print(" ", k, vm[k]["won"], vm[k]["furthest_cleared"], vm[k]["steps"], "|", lap[k]["won"], lap[k]["furthest_cleared"], lap[k]["steps"])
