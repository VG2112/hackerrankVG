"""Apply explicit market commitments while optimizing supported divisible spend."""

from collections import defaultdict
from fractions import Fraction
import re

from request_terms import MONEY, cents


def market_constraints(request, brief, options):
    markets = {o["scope"]["region"] for o in options if o["scope"]["region"]
               and o["scope"]["case_id"] == request["case_id"] and o["ad"]["ad_source"] == "campaign"}
    approved = {o["scope"]["region"] for o in options if o["eligibility"]["eligible"]}
    limits = {}
    sources = []
    for text, source in ((request.get("question", ""), request["case_id"]), (brief["text"], brief["source_id"])):
        common = re.search(r"at least " + MONEY + r" in (?:each|every) approved market", text, re.I)
        coverage = re.search(r"must cover (?:both|all) markets|(?:must|require a booking in) "
                             r"(?:fund )?(?:each|every) approved market", text, re.I)
        for market in sorted(markets):
            amount = re.search(r"(reserve|commit|allocate|spend|market minimum of)\s+"
                               r"(at least |exactly )?" + MONEY + r"\s+(?:in|to|for)\s+"
                               + re.escape(market) + r"(?=$|[^\w-])", text, re.I)
            if not (amount or market in approved and (common or coverage)):
                continue
            current = limits.setdefault(market, {"minimum_cents": 0, "maximum_cents": None})
            minimum = cents(amount[3]) if amount else cents(common[1]) if common else 1
            current["minimum_cents"] = max(current["minimum_cents"], minimum)
            if amount and (amount[2] or "").strip().lower() == "exactly":
                ceiling = current["maximum_cents"]
                current["maximum_cents"] = minimum if ceiling is None else min(ceiling, minimum)
            sources.append(source)
    return limits, sorted(set(sources))


def meets_market_constraints(dollars, limits):
    for market, limit in limits.items():
        spent = dollars.get(market, 0)
        if spent < limit["minimum_cents"] or (limit["maximum_cents"] is not None
                                               and spent > limit["maximum_cents"]):
            return False
    return True


class _Flow:
    """Successive least-cost augmenting paths on an integer-capacity graph."""

    def __init__(self):
        self.graph = defaultdict(list)

    def edge(self, start, end, capacity, cost=Fraction(0)):
        forward = [end, capacity, cost, len(self.graph[end])]
        reverse = [start, 0, -cost, len(self.graph[start])]
        self.graph[start].append(forward)
        self.graph[end].append(reverse)
        return forward

    def run(self, start, end):
        while True:
            distance, parent = {start: Fraction(0)}, {}
            for _ in range(len(self.graph) - 1):
                relaxed = False
                for node, edges in self.graph.items():
                    if node not in distance:
                        continue
                    for edge in edges:
                        dest, left, cost, _ = edge
                        candidate = distance[node] + cost
                        if left and (dest not in distance or candidate < distance[dest]):
                            distance[dest], parent[dest] = candidate, (node, edge)
                            relaxed = True
                if not relaxed:
                    break
            if end not in parent:
                return
            path = []
            node = end
            while node != start:
                node, edge = parent[node]
                path.append(edge)
            amount = min(edge[1] for edge in path)
            for edge in path:
                edge[1] -= amount
                self.graph[edge[0]][edge[3]][1] += amount


def optimize_divisible(options, candidates, limits, group_members, group_limit, budget):
    eligible = [(key, data[2]) for key, data in candidates.items() if not data[1]["reasons"]]
    if not eligible:
        return {} if not limits else None
    rewards = [rank for _, rank in eligible]
    floor_reward = (max(rewards) - min(rewards) + 1) * (budget + 1)
    flow = _Flow()
    flow.edge("start", "budget", budget)
    flow.edge("budget", "group", group_limit if group_limit is not None else budget)
    option_map = {(o["scope"]["scope_id"], o["ad"]["ad_id"]): o for o in options}
    scopes, markets, edges = set(), set(), {}
    for key, rank in eligible:
        option = option_map[key]
        scope, ad = key
        market = option["scope"]["region"]
        caps = option["caps"]
        scope_cap, ad_cap = caps["scope_max_spend_usd"], caps["ad_max_spend_usd"]
        capacity = cents(ad_cap) if ad_cap is not None else budget
        bucket = "group" if ad in group_members else "budget"
        edges[key] = (capacity, flow.edge(bucket, ("scope", scope), capacity, min(rewards) - 1 - rank))
        if scope not in scopes:
            scopes.add(scope)
            flow.edge(("scope", scope), ("market", market), cents(scope_cap) if scope_cap is not None else budget)
        if market not in markets:
            markets.add(market)
            limit = limits.get(market, {})
            floor = limit.get("minimum_cents", 0)
            ceiling = limit.get("maximum_cents")
            ceiling = budget if ceiling is None else min(ceiling, budget)
            floor = min(floor, ceiling)
            flow.edge(("market", market), "end", floor, -floor_reward)
            flow.edge(("market", market), "end", ceiling - floor)
    flow.run("start", "end")
    amounts = {key: capacity - edge[1] for key, (capacity, edge) in edges.items() if capacity != edge[1]}
    spent = defaultdict(int)
    for key, amount in amounts.items():
        spent[option_map[key]["scope"]["region"]] += amount
    return amounts if meets_market_constraints(spent, limits) else None
