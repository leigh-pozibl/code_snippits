"""
three_stage_pyomo_cplex.py

3-stage decomposition:
 - Master (MP) in Pyomo to be solved with CPLEX (MIP)
 - Subproblem A (SP-A) in OR-Tools CP-SAT (scheduling & route choices)
 - Subproblem B (SP-B) in Pyomo (LP) solved with CPLEX

Run locally. Replace toy data with your real instance.
"""

import math
import time
from collections import defaultdict

# Pyomo imports
import pyomo.environ as pyo

# OR-Tools import for CP-SAT
from ortools.sat.python import cp_model

# -------------------------
# Toy instance (replace)
# -------------------------
slot_minutes = 15
horizon_hours = 48
horizon_slots = (horizon_hours * 60) // slot_minutes

data = {}
data['num_dumpers'] = 3
data['products'] = ['P1', 'NBLL', 'P3']

# Rakes: id, qty (tonnes), product, arrival_slot
data['rakes'] = [
    {'id': 'R1', 'qty': 1200, 'product': 'P1',  'arrival_slot': 0},
    {'id': 'R2', 'qty': 800,  'product': 'NBLL','arrival_slot': 2},
    {'id': 'R3', 'qty': 1500, 'product': 'P3',  'arrival_slot': 4},
]

# Destinations: ships (with windows & demand) and stockpiles (min/max)
data['dests'] = [
    {'id': 'ShipA',  'type': 'ship', 'demand': 1500, 'ready_slot': 10, 'deadline_slot': 60},
    {'id': 'Stock1', 'type': 'stockpile', 'demand': None, 'min': 0, 'max': 5000},
    {'id': 'ShipB',  'type': 'ship', 'demand': 1000, 'ready_slot': 30, 'deadline_slot': 120},
]

# Routes: id, dumper, dest index (index into data['dests']), rate_tph, uses_lrp boolean
data['routes'] = [
    {'id': 'r0', 'dumper': 0, 'dest': 0, 'rate_tph': 300, 'uses_lrp': False},
    {'id': 'r1', 'dumper': 0, 'dest': 1, 'rate_tph': 200, 'uses_lrp': False},
    {'id': 'r2', 'dumper': 1, 'dest': 0, 'rate_tph': 250, 'uses_lrp': True},
    {'id': 'r3', 'dumper': 1, 'dest': 2, 'rate_tph': 300, 'uses_lrp': False},
    {'id': 'r4', 'dumper': 2, 'dest': 1, 'rate_tph': 180, 'uses_lrp': False},
    {'id': 'r5', 'dumper': 2, 'dest': 2, 'rate_tph': 200, 'uses_lrp': False},
]

# Clique sets (route indices that cannot operate simultaneously)
data['cliques'] = [
    [0, 2],  # r0 and r2 clash
    [3, 5],  # r3 and r5 clash
]

MAX_SOURCES_PER_SHIP = 2
MAX_DESTS_PER_RAKE = 2  # MP allows up to 2 targets per rake

# -------------------------
# Helper: durations per (rake, route)
# -------------------------
def compute_durations(slot_minutes, rakes, routes):
    dur_slots = {}
    for ri, rake in enumerate(rakes):
        for rj, route in enumerate(routes):
            qty = rake['qty']
            # LRP multiplier: if route uses LRP and product is NBLL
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

# -------------------------
# MASTER (Pyomo + CPLEX)
# -------------------------
def solve_master_pyomo(nogoods, time_limit=10):
    rakes = data['rakes']
    dests = data['dests']
    R = range(len(rakes))
    D = range(len(dests))

    model = pyo.ConcreteModel()
    model.R = pyo.Set(initialize=list(R))
    model.D = pyo.Set(initialize=list(D))

    # x[ri,d] binary: rake ri assigned to dest d
    model.x = pyo.Var(model.R, model.D, domain=pyo.Binary)

    # construct stockpile and ship index lists
    stock_idx = [i for i, dd in enumerate(dests) if dd['type'] == 'stockpile']
    ship_idx = [i for i, dd in enumerate(dests) if dd['type'] == 'ship']

    # Each rake: at most MAX_DESTS_PER_RAKE destinations
    def cons_rake_max(model, ri):
        return sum(model.x[ri, d] for d in model.D) <= MAX_DESTS_PER_RAKE
    model.cons_rake_max = pyo.Constraint(model.R, rule=cons_rake_max)

    # Each ship: at most MAX_SOURCES_PER_SHIP distinct sources
    # We'll count direct rake assignments only here; stockpile->ship selection in MP is optional (could be a variable)
    def cons_ship_sources(model, s):
        # sum of rake assignments to ship s
        return sum(model.x[ri, s] for ri in model.R) <= MAX_SOURCES_PER_SHIP
    model.cons_ship_sources = pyo.Constraint(ship_idx, rule=cons_ship_sources)

    # Add nogood cuts (each nogood is set of (ri,d) pairs)
    model.ng_constraints = pyo.ConstraintList()
    for ng in nogoods:
        if not ng:
            continue
        model.ng_constraints.add(sum(model.x[ri, d] for (ri, d) in ng) <= len(ng) - 1)

    # Objective: maximize tonnes assigned directly to ships (proxy)
    def obj_rule(m):
        return sum(rakes[ri]['qty'] * m.x[ri, s] for ri in m.R for s in ship_idx)
    model.obj = pyo.Objective(rule=obj_rule, sense=pyo.maximize)

    # Solve with CPLEX via Pyomo's SolverFactory
    # This requires CPLEX to be installed and accessible as 'cplex' solver executable
    solver = pyo.SolverFactory('cplex')
    solver.options['timelimit'] = time_limit
    # some Pyomo+CPLEX options can be set here as needed
    result = solver.solve(model, tee=False)

    status = result.solver.status
    termination = result.solver.termination_condition
    if str(termination) not in ('optimal', 'feasible'):
        print("Master Pyomo: no feasible solution (termination: %s)" % str(termination))
        return None

    assign = {}
    for ri in R:
        for d in D:
            assign[(ri, d)] = int(pyo.value(model.x[ri, d]))

    # Note: you can extend MP to include stockpile->ship binary decisions; for simplicity it's omitted here
    sp2ship = {}  # empty for toy example
    return {'assign': assign, 'sp2ship': sp2ship}

# -------------------------
# SUBPROBLEM A (SP-A): OR-Tools CP-SAT
# -------------------------
def solve_sp_route(mp_assign, cp_time_limit=10):
    """
    mp_assign: dict with 'assign': {(ri,d): 0/1}
    Returns (feasible:boolean, result:dict). If infeasible, result may include 'nogood' set for MP.
    """
    model = cp_model.CpModel()
    rakes = data['rakes']; routes = data['routes']; dests = data['dests']
    assign = mp_assign['assign']

    route_choice = {}
    interval = {}
    start = {}
    end = {}

    # Create route selection options for each assigned rake->dest
    for ri in range(len(rakes)):
        for d in range(len(dests)):
            if assign.get((ri, d), 0) != 1:
                continue
            candidates = [rj for rj, rt in enumerate(routes) if rt['dest'] == d]
            if not candidates:
                ng = set((ri, dd) for (ri, dd), v in assign.items() if v == 1)
                return False, {'reason': f'no route for assigned rake {ri} -> dest {d}', 'nogood': ng}
            for rj in candidates:
                var = model.NewBoolVar(f"choice_r{ri}_r{rj}")
                route_choice[(ri, rj)] = var
                dur = DUR_SLOTS[(ri, rj)]
                s = model.NewIntVar(0, horizon_slots, f"start_r{ri}_r{rj}")
                e = model.NewIntVar(0, horizon_slots, f"end_r{ri}_r{rj}")
                interval[(ri, rj)] = model.NewOptionalIntervalVar(s, dur, e, var, f"iv_r{ri}_r{rj}")
                start[(ri, rj)] = s
                end[(ri, rj)] = e
            # exactly one route chosen for this assigned mapping
            model.Add(sum(route_choice[(ri, rj)] for rj in candidates) == 1)
            arrival = rakes[ri]['arrival_slot']
            for rj in candidates:
                model.Add(start[(ri, rj)] >= arrival).OnlyEnforceIf(route_choice[(ri, rj)])

    # Dumper NoOverlap
    for d in range(data['num_dumpers']):
        ivs = []
        for (ri, rj), iv in interval.items():
            if routes[rj]['dumper'] == d:
                ivs.append(iv)
        if ivs:
            model.AddNoOverlap(ivs)

    # Clique conflicts
    for clique in data['cliques']:
        ivs = []
        for (ri, rj), iv in interval.items():
            if rj in clique:
                ivs.append(iv)
        if ivs:
            model.AddNoOverlap(ivs)

    # Ship windows
    for (ri, rj), var in route_choice.items():
        dest_idx = routes[rj]['dest']
        if dests[dest_idx]['type'] == 'ship':
            ready = dests[dest_idx]['ready_slot']
            deadline = dests[dest_idx]['deadline_slot']
            model.Add(start[(ri, rj)] >= ready).OnlyEnforceIf(var)
            model.Add(end[(ri, rj)] <= deadline).OnlyEnforceIf(var)

    # Global FIFO ordering (start order)
    M = horizon_slots
    R = len(rakes)
    num_routes = len(routes)
    for ri in range(R - 1):
        for rj in range(num_routes):
            for rk in range(num_routes):
                if (ri, rj) in route_choice and (ri + 1, rk) in route_choice:
                    model.Add(start[(ri, rj)] <= start[(ri + 1, rk)] + M * (2 - route_choice[(ri, rj)] - route_choice[(ri + 1, rk)]))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = cp_time_limit
    solver.parameters.num_search_workers = 8

    res = solver.Solve(model)
    if res not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        # return nogood equal to MP assignment pattern (crude)
        ng = set((ri, d) for (ri, d), v in assign.items() if v == 1)
        return False, {'reason': 'SP-A infeasible (no schedule found)', 'nogood': ng}

    # Extract schedule tasks
    tasks = []
    for (ri, rj), var in route_choice.items():
        if solver.Value(var) == 1:
            s = solver.Value(start[(ri, rj)])
            dur = DUR_SLOTS[(ri, rj)]
            e = s + dur
            tasks.append({'type': 'rake', 'ri': ri, 'route': rj, 'start': s, 'dur': dur, 'end': e,
                          'product': rakes[ri]['product'], 'qty': rakes[ri]['qty']})
    # SP-A returns scheduled tasks
    return True, {'schedule': tasks}

# -------------------------
# SUBPROBLEM B (SP-B): Pyomo LP (CPLEX)
# -------------------------
def solve_sp_stock_pyomo(schedule_tasks, time_limit=10):
    """
    schedule_tasks: list of tasks from SP-A. We will create events from starts/ends and
    aggregate inflows/outflows per stockpile per event interval.
    """
    dests = data['dests']
    stock_idx = [i for i, dd in enumerate(dests) if dd['type'] == 'stockpile']

    # Build events list
    events = set()
    for t in schedule_tasks:
        events.add(t['start']); events.add(t['end'])
    if not events:
        events = {0, horizon_slots}
    events = sorted(list(events))
    intervals = [(events[i], events[i+1]) for i in range(len(events)-1)]
    T = range(len(intervals))

    model = pyo.ConcreteModel()
    model.P = pyo.Set(initialize=stock_idx)
    model.T = pyo.Set(initialize=list(T))

    # inventory variables: I[p,t] end-of-interval inventory
    model.I = pyo.Var(model.P, model.T, domain=pyo.NonNegativeReals)

    # Build inflow/outflow aggregates per (p,t)
    inflow = defaultdict(float)
    outflow = defaultdict(float)
    for t in schedule_tasks:
        if t['type'] == 'rake':
            route = data['routes'][t['route']]
            dest = route['dest']
            if data['dests'][dest]['type'] == 'stockpile':
                # map to interval containing end time
                et = t['end']
                for ti, (a,b) in enumerate(intervals):
                    if a <= et <= b:
                        inflow[(dest, ti)] += t['qty']
                        break
        # (we don't model explicit stock->ship tasks in this toy skeleton)

    # Inventory balance constraints (simple)
    model.cons = pyo.ConstraintList()
    for p in stock_idx:
        for ti in range(len(intervals)):
            if ti == 0:
                prev = 0.0
            else:
                prev = model.I[p, ti-1]
            infl = inflow.get((p, ti), 0.0)
            out = outflow.get((p, ti), 0.0)
            # I_t >= prev + infl - out
            model.cons.add(model.I[p, ti] >= prev + infl - out)
            # capacity upper bound
            maxcap = data['dests'][p].get('max', None)
            if maxcap is not None:
                model.cons.add(model.I[p, ti] <= maxcap)

    # objective: dummy (feasibility)
    model.obj = pyo.Objective(expr=0.0, sense=pyo.minimize)

    solver = pyo.SolverFactory('cplex')
    solver.options['timelimit'] = time_limit
    res = solver.solve(model, tee=False)
    term = res.solver.termination_condition
    if str(term) not in ('optimal', 'feasible'):
        return False, {'status': str(term)}
    return True, {'status': str(term)}

# -------------------------
# Outer decomposition loop
# -------------------------
def decomp_loop_pyomo(max_iters=20):
    nogoods = []
    best_solution = None

    for it in range(max_iters):
        print(f"\n--- Iteration {it+1} ---")
        mp = solve_master_pyomo(nogoods, time_limit=10)
        if mp is None:
            print("Master infeasible or no solution")
            break
        print("Master produced assignment")

        feasible_a, res_a = solve_sp_route(mp, cp_time_limit=10)
        if not feasible_a:
            print("SP-A infeasible:", res_a.get('reason'))
            ng = res_a.get('nogood')
            if ng:
                nogoods.append(ng)
            else:
                # fallback: forbid full mp assignment pattern
                ng2 = set((ri, d) for (ri, d), v in mp['assign'].items() if v == 1)
                nogoods.append(ng2)
            continue

        schedule = res_a['schedule']
        print("SP-A feasible; schedule tasks:", schedule)

        feasible_b, res_b = solve_sp_stock_pyomo(schedule, time_limit=10)
        if not feasible_b:
            print("SP-B infeasible:", res_b)
            # add nogood forbidding this master assignment
            ng2 = set((ri, d) for (ri, d), v in mp['assign'].items() if v == 1)
            nogoods.append(ng2)
            continue

        # feasible both -> done
        print("Found feasible overall solution")
        best_solution = {'mp': mp, 'schedule': schedule}
        break

    if best_solution is None:
        print("No feasible solution found in iterations")
    return best_solution

if __name__ == "__main__":
    sol = decomp_loop_pyomo(max_iters=10)
    if sol:
        print("\nSolution summary:")
        for t in sol['schedule']:
            print(t)
    else:
        print("No feasible solution returned.")
