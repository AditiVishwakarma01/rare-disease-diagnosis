"""HPO DAG: parents, children, and precomputed transitive closures.
Closures are computed once and pickled. Computing sub(q) on the fly during
search is the most likely cause of an unusably slow planner."""
import json, pickle, sys
from collections import defaultdict
from pathlib import Path


def _curie(uri: str) -> str:
    return uri.rsplit("/", 1)[-1].replace("_", ":")


class Ontology:
    def __init__(self, parents, children, terms, names):
        self.parents = parents          # term -> set of direct parents
        self.children = children        # term -> set of direct children
        self.terms = terms              # all non-obsolete term ids
        self.names = names              # term -> label
        self._anc = {}
        self._desc = {}
        self._build_closures()

    def _build_closures(self):
        sys.setrecursionlimit(50000)

        def anc(t):
            if t in self._anc:
                return self._anc[t]
            self._anc[t] = set()        # guards against cycles
            out = set()
            for p in self.parents.get(t, ()):
                out.add(p)
                out |= anc(p)
            self._anc[t] = out
            return out

        def desc(t):
            if t in self._desc:
                return self._desc[t]
            self._desc[t] = set()
            out = set()
            for c in self.children.get(t, ()):
                out.add(c)
                out |= desc(c)
            self._desc[t] = out
            return out

        for t in self.terms:
            anc(t)
        for t in self.terms:
            desc(t)

    def ancestors(self, t):
        return self._anc.get(t, set())

    def descendants(self, t):
        return self._desc.get(t, set())

    def sub(self, q):
        """q together with its descendants."""
        return {q} | self._desc.get(q, set())

    def close_under_ancestors(self, terms):
        out = set(terms)
        for t in terms:
            out |= self.ancestors(t)
        return out


def build_from_hp_json(path) -> Ontology:
    g = json.load(open(path))["graphs"][0]
    parents, children = defaultdict(set), defaultdict(set)
    terms, names = set(), {}
    for n in g.get("nodes", []):
        cid = _curie(n["id"])
        if not cid.startswith("HP:"):
            continue
        if n.get("meta", {}).get("deprecated"):
            continue
        terms.add(cid)
        if "lbl" in n:
            names[cid] = n["lbl"]
    for e in g.get("edges", []):
        if e.get("pred") != "is_a":
            continue
        c, p = _curie(e["sub"]), _curie(e["obj"])
        if c in terms and p in terms:
            parents[c].add(p)
            children[p].add(c)
    return Ontology(parents, children, terms, names)


def load_or_build(raw="data/raw/hp.json", cache="data/processed/ontology.pkl") -> Ontology:
    cache = Path(cache)
    if cache.exists():
        return pickle.load(open(cache, "rb"))
    ont = build_from_hp_json(raw)
    cache.parent.mkdir(parents=True, exist_ok=True)
    sys.setrecursionlimit(50000)
    pickle.dump(ont, open(cache, "wb"))
    return ont
