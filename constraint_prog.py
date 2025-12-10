"""
Decomposition skeleton: CP master (OR-Tools CP-SAT) + LP subproblem (PuLP or Gurobi)

- Master: chooses 1 option per rake (option = dumper, route, destination).
  Uses optional intervals, NoOverlap for dumpers and cliques, FIFO rake ordering,
  and a simple objective (maximize tonnes to ships).
- Subproblem: event-based LP that checks stockpile inventories, LRP fines,
  route capacity usage during intervals, and ship demands.
- If LP infeasible, add a nogood cut forbidding the exact selected set of options
  (a simple, practical feasibility cut) and resolve master.

This is intentionally compact and readable rather than fully optimized.
Adapt to your full dataset by generating more realistic options per rake.
"""

import math
import time
from collections import defaultdict

# Try to import OR-Tools and PuLP/Gurobi. If not installed, instructions above explain how to install.
try:
    from ortools.sat.python import cp_model
except Exception as e:
    raise ImportError("OR-Tools not found. Install via `pip install ortools`. Error: %s" % e)

# Use PuLP by default for LP. If you prefer Gurobi, replace LP sections with gurobipy.
try:
    import pulp
except Exception as e:
    raise ImportError("PuLP not found. Install via `pip install pulp`. Error: %s" % e)

# ---------------------------
# Example data (toy instance)
# ---------------------------
slot_minutes = 15
horizon_hours = 48
horizon_slots = (horizon_hours * 60) // slot_minutes

data = {}
data['num_dumpers'] = 3
data['products'] = ['P1', 'NBLL', 'P3']

# rakes: id, qty (tonnes), product, arrival_slot
data['rakes'] = [
    {'id': 'R1', 'qty': 1200, 'product': 'P1',  'arrival_slot': 0},
    {'id': 'R2', 'qty': 800,  'product': 'NBLL','arrival_slot': 2},
    {'id': 'R3', 'qty': 1500, 'product': 'P3',  'arrival_slot': 4},
]

# destinations: ships (with windows) and stockpiles
data['dests'] = [
    {'id': 'ShipA',  'type': 'ship', 'demand': 1500, 'ready_slot': 10, 'deadline_slot': 60},
    {'id': 'Stock1', 'type': 'stockpile', 'demand': None},
    {'id': 'ShipB',  'type': 'ship', 'demand': 1000, 'ready_slot': 30, 'deadline_slot': 120},
]

# routes: route id, dumper index, dest index, rate t/h, uses_lrp
data['routes'] = [
    {'id': 'r0', 'dumper': 0, 'dest': 0, 'rate_tph': 300, 'uses_lrp': False},
    {'id': 'r1', 'dumper': 0, 'dest': 1, 'rate_tph': 200, 'uses_lrp': False},
    {'id': 'r2', 'dumper': 1, 'dest': 0, 'rate_tph': 250, 'uses_lrp': True},
    {'id': 'r3', 'dumper': 1, 'dest': 2, 'rate_tph': 300, 'uses_lrp': False},
    {'id': 'r4', 'dumper': 2, 'dest': 1, 'rate_tph': 180, 'uses_lrp': False},
    {'id': 'r5', 'dumper': 2, 'dest': 2, 'rate_tph': 200, 'uses_lrp': False},
]

# cliques: lists of route indices that cannot operate simultaneously
data['cliques'] = [
    [0, 2],  # r0 and r2 clash
    [3, 5],  # r3 and r5 clash
]

MAX_SOURCES_PER_SHIP = 2

# Precompute durations (in slots) for each (rake, route) option
def compute_durations(slot_minutes, rakes, routes):
    dur_slots = {}
    for ri, rake in enumerate(rakes):
        for rj, route in enumerate(routes):
            qty = rake['qty']
            if route.get('uses_lrp') and rake['product'] == 'NBLL':
                qty_through = math.ceil(1.1 * qty)
            else:
                qty_through = qty
            tph = route['rate_tph']
            tpslot = tph * (slot_minutes / 60.0)
            dur = max(1, math.ceil(qty_through / tpslot))
            dur_slots[(ri, rj)] = dur
    return dur_slots

DUR_SLOTS = compute_durations(slot_minutes, data['rakes'], data['routes'])

# ---------------------------
# Master (CP) builder
# ---------------------------
def build_master_and_solve(nogoods):
    """
    nogoods: list of sets of (ri,rj) pairs that must not be all selected together.
             each nogood is a set of option indices (ri,rj).
    Returns: candidate schedule S or None if no feasible solution.
    S is a dict with keys:
       'select': {(ri,rj): 0/1}, 'start': {(ri,rj): start_slot}, 'dur': {(ri,rj): dur}
    """
    model = cp_model.CpModel()
    rakes = data['rakes']
    routes = data['routes']
    num_rakes = len(rakes)
    num_routes = len(routes)

    # decision variables
    select = {}
    start = {}
    end = {}
    interval = {}
    for ri in range(num_rakes):
        for rj in range(num_routes):
            select[(ri, rj)] = model.NewBoolVar(f"sel_r{ri}_opt{rj}")
            dur = DUR_SLOTS[(ri, rj)]
            s = model.NewIntVar(0, horizon_slots, f"start_r{ri}_opt{rj}")
            e = model.NewIntVar(0, horizon_slots, f"end_r{ri}_opt{rj}")
            interval[(ri, rj)] = model.NewOptionalIntervalVar(s, dur, e, select[(ri, rj)], f"iv_r{ri}_opt{rj}")
            start[(ri, rj)] = s
            end[(ri, rj)] = e

    # exactly one option per rake (simpler; can be <=2 for splits)
    for ri in range(num_rakes):
        model.Add(sum(select[(ri, rj)] for rj in range(num_routes)) == 1)
        arrival = rakes[ri]['arrival_slot']
        for rj in range(num_routes):
            model.Add(start[(ri, rj)] >= arrival).OnlyEnforceIf(select[(ri, rj)])

    # dumper no-overlap
    for d in range(data['num_dumpers']):
        ivs = []
        for ri in range(num_rakes):
            for rj, route in enumerate(routes):
                if route['dumper'] == d:
                    ivs.append(interval[(ri, rj)])
        if ivs:
            model.AddNoOverlap(ivs)

    # clique no-overlap
    for clique in data['cliques']:
        ivs = []
        for ri in range(num_rakes):
            for rj in clique:
                ivs.append(interval[(ri, rj)])
        if ivs:
            model.AddNoOverlap(ivs)

    # ship source limit: at most MAX_SOURCES_PER_SHIP distinct dumpers feed a ship
    source_used = {}
    for si, dest in enumerate(data['dests']):
        if dest['type'] != 'ship':
            continue
        for d in range(data['num_dumpers']):
            source_used[(si, d)] = model.NewBoolVar(f"src_ship{si}_d{d}")
        for d in range(data['num_dumpers']):
            sels = []
            for ri in range(num_rakes):
                for rj, route in enumerate(routes):
                    if route['dumper'] == d and route['dest'] == si:
                        sels.append(select[(ri, rj)])
            if sels:
                model.AddMaxEquality(source_used[(si, d)], sels)
            else:
                model.Add(source_used[(si, d)] == 0)
        model.Add(sum(source_used[(si, d)] for d in range(data['num_dumpers'])) <= MAX_SOURCES_PER_SHIP)

    # ship windows: start/end constraints for options that target ships
    for ri in range(num_rakes):
        for rj, route in enumerate(routes):
            dest_idx = route['dest']
            dest = data['dests'][dest_idx]
            if dest['type'] == 'ship':
                model.Add(start[(ri, rj)] >= dest['ready_slot']).OnlyEnforceIf(select[(ri, rj)])
                model.Add(end[(ri, rj)] <= dest['deadline_slot']).OnlyEnforceIf(select[(ri, rj)])

    # FIFO ordering of rakes across system (start_i <= start_i+1) by big-M linking
    for ri in range(len(data['rakes']) - 1):
        M = horizon_slots
        for rj in range(num_routes):
            for rk in range(num_routes):
                model.Add(start[(ri, rj)] <= start[(ri + 1, rk)] + M * (2 - select[(ri, rj)] - select[(ri + 1, rk)]))

    # add nogood cuts: each nogood is a set of (ri,rj) pairs that must not all be 1 simultaneously
    # we forbid the exact combination by sum(selected_pairs) <= |nogood|-1
    for ng in nogoods:
        if len(ng) == 0:
            continue
        model.Add(sum(select[pair] for pair in ng) <= len(ng) - 1)

    # objective: maximize tonnes scheduled to ships (proxy)
    obj_terms = []
    for ri, rake in enumerate(data['rakes']):
        for rj, route in enumerate(routes):
            if data['dests'][route['dest']]['type'] == 'ship':
                # multiply boolean by quantity using linearization trick via IntVar
                q = rake['qty']
                # small proxy: add select * qty (CP-SAT supports linear int*int since both are ints)
                obj_terms.append(select[(ri, rj)] * q)
    model.Maximize(sum(obj_terms))

    # solve
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = 10
    solver.parameters.num_search_workers = 8
    status = solver.Solve(model)

    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        print("Master: no feasible integer solution")
        return None

    # extract schedule S
    S = {'select': {}, 'start': {}, 'dur': {}}
    for ri in range(len(data['rakes'])):
        for rj in range(len(routes)):
            val = solver.Value(select[(ri, rj)])
            S['select'][(ri, rj)] = int(val)
            if val == 1:
                s = solver.Value(start[(ri, rj)])
                d = DUR_SLOTS[(ri, rj)]
                S['start'][(ri, rj)] = int(s)
                S['dur'][(ri, rj)] = int(d)
    return S

# ---------------------------
# Subproblem: LP builder & solver
# ---------------------------
def build_and_solve_lp(S):
    """
    S: schedule from master
    Build an event list from chosen intervals and solve inventory LP.
    Returns (feasible:bool, info:dict)
    info includes delivered amounts, unmet demand, and maybe duals if available.
    """

    # Collect chosen options
    chosen = [(ri, rj) for (ri, rj), v in S['select'].items() if v == 1]
    if not chosen:
        return False, {'reason': 'no choices'}

    # Build event times from start & end slots
    events = set()
    for (ri, rj) in chosen:
        s = S['start'][(ri, rj)]
        d = S['dur'][(ri, rj)]
        events.add(s)
        events.add(s + d)
    events = sorted(events)
    # create intervals between events
    intervals = []
    for i in range(len(events) - 1):
        intervals.append((events[i], events[i + 1]))  # half-open [start, end)
    if not intervals:
        intervals = [(0, horizon_slots)]

    # Build LP
    prob = pulp.LpProblem("LP_subproblem", pulp.LpMinimize)

    # Variables:
    # q_r_o: quantity of rake r assigned to chosen option o (we assume entire rake assigned to selected option)
    # but keep variable for completeness
    q = {}
    for (ri, rj) in chosen:
        q[(ri, rj)] = pulp.LpVariable(f"q_{ri}_{rj}", lowBound=0, upBound=data['rakes'][ri]['qty'])

    # inventory variables: I_sp_p_t (for each stockpile, product, interval index)
    stockpiles = [i for i, d in enumerate(data['dests']) if d['type'] == 'stockpile']
    products = data['products']
    I = {}
    # initialize inventory at t=0 as 0 for simplicity; you can pass initial inventories in data
    initial_inventory = defaultdict(lambda: 0.0)
    for sp in stockpiles:
        for p in products:
            for ti in range(len(intervals)):
                I[(sp, p, ti)] = pulp.LpVariable(f"I_sp{sp}_p{p}_t{ti}", lowBound=0)

    # ship delivered variables & unmet variables
    delivered = {}
    unmet = {}
    ships = [i for i, d in enumerate(data['dests']) if d['type'] == 'ship']
    for s in ships:
        for p in products:
            delivered[(s, p)] = pulp.LpVariable(f"del_s{s}_p{p}", lowBound=0)
            unmet[(s, p)] = pulp.LpVariable(f"unmet_s{s}_p{p}", lowBound=0)

    # Objective: minimize total unmet demand (feasibility check). Could be maximize delivered instead.
    prob += pulp.lpSum([unmet[(s, p)] for (s, p) in unmet.keys()])

    # Constraints:

    # Rake quantity split: For each chosen (ri,rj), if q variable exists, we can force it to equal full rake qty
    # since master selected exactly one option per rake, we set q = full qty
    for (ri, rj) in chosen:
        prob += q[(ri, rj)] == data['rakes'][ri]['qty']

    # Route capacity per interval: for each route and interval, total quantity routed through that route during the interval
    # must be <= route_capacity * interval_length (in hours). We map chosen q's to intervals via S start/dur overlap.
    for rj, route in enumerate(data['routes']):
        for ti, (t0, t1) in enumerate(intervals):
            # capacity in this interval (tonnes)
            interval_hours = (t1 - t0) * (slot_minutes / 60.0)
            cap = route['rate_tph'] * interval_hours
            # sum q of chosen that use this route and overlap interval <= cap
            overlap_sum = []
            for (ri, rjj) in chosen:
                if rjj != rj:
                    continue
                s = S['start'][(ri, rj)]
                dur = S['dur'][(ri, rj)]
                # check overlap
                if not (s >= t1 or (s + dur) <= t0):
                    # overlaps -> this q contributes at most q (we assume it occupies full interval portion; for simplicity we allow full q)
                    # A more precise model would fraction q by overlap fraction; for toy model we approximate.
                    overlap_sum.append(q[(ri, rj)])
            if overlap_sum:
                prob += pulp.lpSum(overlap_sum) <= cap

    # Inventory balance across intervals for each stockpile and product
    # We'll treat inflows to stockpile coming from q variables that have dest==sp
    for sp in stockpiles:
        for p in products:
            for ti, (t0, t1) in enumerate(intervals):
                inflow_terms = []
                outflow_terms = []
                # inflow: q's that have route dest == sp and whose interval overlaps ti
                for (ri, rj) in chosen:
                    route = data['routes'][rj]
                    if route['dest'] != sp:
                        continue
                    # check product match
                    if data['rakes'][ri]['product'] != p:
                        continue
                    s = S['start'][(ri, rj)]
                    dur = S['dur'][(ri, rj)]
                    if not (s >= t1 or (s + dur) <= t0):
                        inflow_terms.append(q[(ri, rj)])
                # outflow: flows from stockpile to ships (not modelled per-interval in detail here),
                # so for simplicity we will let LP allocate from stockpile to satisfy ship demands across whole horizon.
                # For a more detailed model you should split flows per interval subject to routes from stockpile to ship capacities.
                # Inventory constraints: I(t) = I(t-1) + inflow - outflow
                if ti == 0:
                    prev = initial_inventory[(sp, p)]
                else:
                    prev = I[(sp, p, ti - 1)]
                # Introduce slack variable for outflow sum across intervals (we won't model per-interval outflow here)
                # For toy feasibility, we simply say I(t) >= sum(inflow up to t) - bigM (relaxed).
                prob += I[(sp, p, ti)] >= prev + pulp.lpSum(inflow_terms) - 1e6  # weak constraint placeholder

    # Ship demand satisfaction:
    for s in ships:
        demand = 0
        # get demand (if defined) across products
        dest = data['dests'][s]
        if dest['demand'] is None:
            demand = 0
        else:
            demand = dest['demand']
        # delivered is sum of q that directly target this ship with matching product plus stockpile-sourced flows (not modelled in detail)
        direct_terms = []
        for (ri, rj) in chosen:
            route = data['routes'][rj]
            if route['dest'] != s:
                continue
            # product mismatch ignored (assuming demands refer to the product types included)
            direct_terms.append(q[(ri, rj)])
        # For this toy LP, we only consider direct deliveries. In full model add stockpile->ship flows.
        prob += delivered[(s, data['rakes'][chosen[0][0]]['product'] if False else data['products'][0])] >= 0  # placeholder variable usage
        # enforce demand: sum(direct_terms) + stockpile_deliveries + unmet = demand
        # For simplicity, we map all delivered variables to the main product bucket (toy)
        # Compute total_direct
        total_direct = pulp.lpSum(direct_terms) if direct_terms else 0
        # If demand defined:
        if dest['demand'] is not None:
            # create an aggregated delivered variable for ship s total
            prob += total_direct + unmet[(s, data['products'][0])] >= dest['demand']
            # note: this is a toy simplification; in the full model, sum across products, flows, and inventory sources.

    # LRP stoichiometry: if NBLL flows via an LRP route, ensure extra input 1.1 factor and fines return
    # For this toy LP we will only ensure that q on LRP routes equals 1.1 * delivered to ship via that route.
    # (Given our simplifications above, we don't implement detailed LRP flows.)

    # Solve LP
    solver = pulp.PULP_CBC_CMD(msg=0, timeLimit=10)
    result = prob.solve(solver)
    lp_status = pulp.LpStatus[result]
    feasible = lp_status == 'Optimal' or lp_status == 'Feasible'

    info = {'status': lp_status}
    # compute total unmet
    if feasible:
        total_unmet = sum(pulp.value(unmet[(s, p)]) for (s, p) in unmet)
        info['total_unmet'] = total_unmet
    else:
        info['reason'] = 'LP infeasible or not optimal'

    # For debugging: record which chosen options existed and q values
    info['chosen'] = chosen
    info['q'] = {}
    for (ri, rj) in chosen:
        try:
            info['q'][(ri, rj)] = pulp.value(q[(ri, rj)])
        except Exception:
            info['q'][(ri, rj)] = None

    return feasible, info

# ---------------------------
# Outer loop: master-subproblem iterations
# ---------------------------
def decomp_loop(max_iters=30):
    nogoods = []   # list of sets of (ri,rj) tuples to forbid
    best_feasible = None
    best_info = None

    start_time = time.time()
    for it in range(max_iters):
        print(f"\nIteration {it+1}, nogoods={len(nogoods)}")
        S = build_master_and_solve(nogoods)
        if S is None:
            print("Master returned no candidate. Stopping.")
            break
        print("Master produced candidate S; chosen options:")
        chosen = [(ri,rj) for (ri,rj), v in S['select'].items() if v==1]
        for (ri, rj) in chosen:
            r = data['rakes'][ri]
            route = data['routes'][rj]
            print(f"  Rake {r['id']} -> route {route['id']} -> dest {data['dests'][route['dest']]['id']} start {S['start'][(ri,rj)]} dur {S['dur'][(ri,rj)]}")

        feasible, info = build_and_solve_lp(S)
        print("Subproblem LP status:", info.get('status'), "feasible?", feasible)
        if feasible:
            print("Found feasible schedule (LP). Info:", info)
            best_feasible = S
            best_info = info
            break
        else:
            # Add nogood cut forbidding this exact combination of choices
            ng = set(chosen)
            nogoods.append(ng)
            print("LP infeasible. Adding nogood (forbidding this exact selection) and iterating.")
    total_time = time.time() - start_time
    print("\nFinished loop. Time:", total_time)
    return best_feasible, best_info

if __name__ == "__main__":
    S, info = decomp_loop(max_iters=10)
    if S:
        print("\nFeasible schedule found. Chosen options:")
        for (ri, rj), val in S['select'].items():
            if val == 1:
                route = data['routes'][rj]
                print(f"  Rake {data['rakes'][ri]['id']} -> Route {route['id']} -> Dest {data['dests'][route['dest']]['id']} start {S['start'][(ri,rj)]} dur {S['dur'][(ri,rj)]}")
    else:
        print("No feasible schedule found within iterations.")
