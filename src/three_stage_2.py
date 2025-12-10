"""
three_stage_end_to_end.py

End-to-end 3-stage decomposition skeleton:
- Master (Pyomo MIP -> CPLEX preferred, else CBC/GLPK)
- SP-A (OR-Tools CP-SAT) scheduling & route selection
- SP-B (Pyomo LP -> same solver stack as Master) stockpile inventory verification

Run locally. Replace toy `data` with your real instance as needed.
"""

import math
import time
from collections import defaultdict

# Pyomo imports
import pyomo.environ as pyo

# OR-Tools CP-SAT
from ortools.sat.python import cp_model

# ----------------------------
# Toy data (replace with real)
# ----------------------------
data = {}

# -----------------------------
# Dumpers
# -----------------------------
data["dumpers"] = ["D1", "D2", "D3", "D4", "D5"]

# -----------------------------
# Stockpiles
# -----------------------------
data["stockpiles"] = {
    "SP1": {"products": ["P1","P2"], "min": 0, "max": 5000},
    "SP2": {"products": ["P1","P3"], "min": 0, "max": 4000},
    "SP3": {"products": ["P2","P3"], "min": 0, "max": 3000},
}

# -----------------------------
# Rakes
# -----------------------------
data["rakes"] = {
    f"R{i}": {"product": f"P{(i%3)+1}", "tonnes": 500 + 100*(i%3)}
    for i in range(1,11)
}

# -----------------------------
# Ships
# -----------------------------
data["ships"] = {
    "S1": {"demand": {"P1": 1200, "P2": 800}},
    "S2": {"demand": {"P2": 900, "P3": 700}},
    "S3": {"demand": {"P1": 1000, "P3": 1200}},
}

# -----------------------------
# Feasible rake→ship assignments
# (only include rakes compatible with ship demand)
# -----------------------------
data["feasible_rake_ships"] = []
for r, rinfo in data["rakes"].items():
    for s, sinfo in data["ships"].items():
        if rinfo["product"] in sinfo["demand"]:
            data["feasible_rake_ships"].append((r,s))

# -----------------------------
# Rake→stockpile compatibility
# -----------------------------
data["rake_stockpiles"] = {}
for r, rinfo in data["rakes"].items():
    data["rake_stockpiles"][r] = [sp for sp, spinfo in data["stockpiles"].items() 
                                  if rinfo["product"] in spinfo["products"]]

# -----------------------------
# Routes
# -----------------------------
data["routes"] = {
    "route1": {"from":"D1","to":"SP1","duration":1},
    "route2": {"from":"D2","to":"SP2","duration":2},
    "route3": {"from":"SP1","to":"S1","duration":1},
    "route4": {"from":"SP2","to":"S2","duration":1},
    "route5": {"from":"D3","to":"S3","duration":2},
    "route6": {"from":"SP3","to":"S3","duration":1},
}

# Optional: feasible routes per rake
data["feasible_routes"] = {r: list(data["routes"].keys()) for r in data["rakes"]}

# Route clash cliques (simple example)
data["route_cliques"] = [
    ["route1","route3"],  # these routes cannot be active at same time
    ["route2","route4"],
    ["route5","route6"]
]

# -----------------------------
# Time horizon (discretized)
# -----------------------------
data["horizon"] = 24  # 24 time units


MAX_SOURCES_PER_SHIP = 2
MAX_DESTS_PER_RAKE = 2  # allow up to 2 destinations per rake in master

# ----------------------------
# Helpers
# ----------------------------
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

def choose_pyomo_solver(preferred='cplex', time_limit=10):
    """
    Pick a solver for Pyomo. Try CPLEX first (preferred), else CBC, else GLPK.
    Returns (solver_name, solver_obj) where solver_obj is a pyomo.SolverFactory instance.
    """
    # Try CPLEX
    # try:
    #     solver = pyo.SolverFactory('cplex')
    #     # test whether solver available by attempting to call version (quiet)
    #     solver.available()  # may raise
    #     solver.options['timelimit'] = time_limit
    #     return 'cplex', solver
    # except Exception:
    #     pass
    # Try HiGHS
    try:
        solver = pyo.SolverFactory('highs')
        if solver.available():
            # HiGHS uses seconds limit via options
            solver.options['time_limit'] = time_limit
            return 'highs', solver
    except Exception:
        pass
    # Try CBC
    try:
        solver = pyo.SolverFactory('cbc')
        solver.available()
        solver.options['timelimit'] = time_limit
        return 'cbc', solver
    except Exception:
        pass
    # Try GLPK
    try:
        solver = pyo.SolverFactory('glpk')
        solver.available()
        solver.options['tmlim'] = time_limit
        return 'glpk', solver
    except Exception:
        pass
    raise RuntimeError("No suitable Pyomo solver (cplex, cbc, glpk) found on this system.")

# ----------------------------
# Stage 1: Master (Pyomo MIP)
# chooses binary assignment x[ri,d] (ri rake index, d dest index)
# ----------------------------
def solve_master_pyomo(nogoods, time_limit=10):
    
    M = pyo.ConcreteModel()

    R = list(data["rakes"].keys())
    S = list(data["ships"].keys())
    D = list(data["dumpers"])
    SP = list(data["stockpiles"])
    sources = D + SP

    feasible_rake_ships = data["feasible_rake_ships"]
    rake_stockpiles = data.get("rake_stockpiles", {})

    PRODUCTS = list(set(r['product'] for r in data['rakes'].values()))

    # Variables
    M.x = pyo.Var(feasible_rake_ships, bounds=(0,1))
    M.to_stockpile = pyo.Var(R, SP, bounds=(0,1))
    M.use_source = pyo.Var(S, sources, within=pyo.Binary)

    # Nogood cuts to prevent repeating infeasible patterns
    M.nogood_constraints = pyo.ConstraintList()
    for ng in nogoods:
        if not ng:
            continue
        # Each nogood is a set of (rake, dest) assignments to forbid
        terms = []
        for (r, dest) in ng:
            # Check if it's a ship assignment
            if (r, dest) in feasible_rake_ships:
                terms.append(M.x[r, dest])
            # Check if it's a stockpile assignment
            elif r in R and dest in SP:
                terms.append(M.to_stockpile[r, dest])
        if terms:
            # At least one assignment in the nogood must be different (set to 0)
            M.nogood_constraints.add(sum(terms) <= len(terms) - 1)

    # Each rake assigned to ≤2 sinks
    def cons_rake_two_sinks(m, r):
        ship_terms = sum(m.x[r,s] for (r2,s) in feasible_rake_ships if r2==r)
        stock_terms = sum(m.to_stockpile[r,p] for p in rake_stockpiles.get(r,[]))
        return ship_terms + stock_terms <= 1
    M.cons_rake_two_sinks = pyo.Constraint(R, rule=cons_rake_two_sinks)

    # Note: We don't link direct rake→ship assignments to specific dumper sources here
    # because the master problem doesn't know which dumper will handle each rake-ship pair.
    # That information is only determined later in SP-A when specific routes are selected.
    # The use_source variables will primarily track stockpile sources in the master.

    # For stockpile assignments, link to ship sources
    # Only create link if there's potential for stockpile to feed ships
    M.stockpile_constraints = pyo.ConstraintList()
    for r in R:
        for sp in rake_stockpiles.get(r, []):
            # Check if this stockpile can accept this rake's product
            if data["rakes"][r]["product"] in data["stockpiles"][sp]["products"]:
                # Conservative: if rake goes to stockpile, stockpile could feed any ship
                # In a more detailed model, you'd have explicit sp→ship flow variables
                for s in S:
                    # This says: if rake r assigned to stockpile sp, then sp can be a source for ship s
                    M.stockpile_constraints.add(M.to_stockpile[r, sp] <= M.use_source[s, sp])

    # ≤2 sources per ship
    def cons_ship_sources(m, s):
        return sum(m.use_source[s,src] for src in sources) <= 2
    M.cons_ship_sources = pyo.Constraint(S, rule=cons_ship_sources)

    # Ship demand per product
    def cons_ship_product_demand(m, s, p):
        return sum(M.x[r2,s2]*data["rakes"][r2]["tonnes"]
                   for (r2,s2) in feasible_rake_ships
                   if s2==s and data["rakes"][r2]["product"]==p) <= data["ships"][s]["demand"].get(p,0)
    M.cons_ship_product_demand = pyo.Constraint(S, PRODUCTS, rule=cons_ship_product_demand)

    # Objective
    M.obj = pyo.Objective(
        expr=sum(M.x[r,s]*data["rakes"][r]["tonnes"] for (r,s) in feasible_rake_ships),
        sense=pyo.maximize
    )

    # Solve
    solver_name, solver = choose_pyomo_solver(preferred='cplex', time_limit=time_limit)
    print(f"Using Pyomo solver: {solver_name}")
    res = solver.solve(M, tee=False)
    term = res.solver.termination_condition
    if str(term) not in ('optimal', 'feasible'):
        print("Master: no feasible solution (termination: %s)" % str(term))
        return None

    # Extract fractional rake-ship assignments
    x_values = {}
    for (r, s) in feasible_rake_ships:
        x_values[(r, s)] = pyo.value(M.x[r, s])

    # Extract stockpile assignments
    stockpile_values = {}
    for r in R:
        for p in SP:
            stockpile_values[(r, p)] = pyo.value(M.to_stockpile[r, p])

    # Extract source usage
    source_usage = {}
    for s in S:
        for src in sources:
            source_usage[(s, src)] = pyo.value(M.use_source[s, src])

    return {
        'x': x_values,
        'to_stockpile': stockpile_values,
        'source_usage': source_usage
    }

# ----------------------------
# Stage 2: SP-A (OR-Tools CP-SAT)
# For every assigned (ri->dest), choose a route option (route.dest == dest)
# and schedule an interval (duration from DUR_SLOTS). Enforce NoOverlap on dumpers and cliques.
# ----------------------------
def solve_sp_route(mp_assign, cp_time_limit=10):
    model = cp_model.CpModel()
    rakes = data['rakes']; routes = data['routes']; dests = data['dests']
    assign = mp_assign['assign']

    route_choice = {}   # (ri,rj) -> BoolVar
    interval = {}
    start = {}
    end = {}

    # Create route choices and intervals for each assigned rake->dest
    for ri in range(len(rakes)):
        for d in range(len(dests)):
            if assign.get((ri, d), 0) != 1:
                continue
            candidates = [rj for rj, rt in enumerate(routes) if rt['dest'] == d]
            if not candidates:
                ng = set((ri, dd) for (ri, dd), v in assign.items() if v == 1)
                return False, {'reason': f'no route for assigned rake {ri} -> dest {d}', 'nogood': ng}
            # one choice among candidates
            for rj in candidates:
                var = model.NewBoolVar(f"choice_r{ri}_r{rj}")
                route_choice[(ri, rj)] = var
                dur = DUR_SLOTS[(ri, rj)]
                s = model.NewIntVar(0, horizon_slots, f"start_r{ri}_r{rj}")
                e = model.NewIntVar(0, horizon_slots, f"end_r{ri}_r{rj}")
                iv = model.NewOptionalIntervalVar(s, dur, e, var, f"iv_r{ri}_r{rj}")
                interval[(ri, rj)] = iv
                start[(ri, rj)] = s
                end[(ri, rj)] = e
            model.Add(sum(route_choice[(ri, rj)] for rj in candidates) == 1)
            arrival = rakes[ri]['arrival_slot']
            for rj in candidates:
                model.Add(start[(ri, rj)] >= arrival).OnlyEnforceIf(route_choice[(ri, rj)])

    # Minimally create dummy sp2ship tasks if any (for completeness)
    # (In a full implementation you'd create route options for stockpile->ship arcs.)

    # Dumper NoOverlap
    for d in range(data['num_dumpers']):
        ivs = []
        for (ri, rj), iv in interval.items():
            if routes[rj]['dumper'] == d:
                ivs.append(iv)
        if ivs:
            model.AddNoOverlap(ivs)

    # Clique NoOverlap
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

    # FIFO order (global): ensure rake ri starts <= start of rake ri+1
    M = horizon_slots
    R = len(rakes)
    num_routes = len(routes)
    for ri in range(R - 1):
        for rj in range(num_routes):
            for rk in range(num_routes):
                if (ri, rj) in route_choice and (ri + 1, rk) in route_choice:
                    model.Add(start[(ri, rj)] <= start[(ri+1, rk)] + M * (2 - route_choice[(ri, rj)] - route_choice[(ri+1, rk)]))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = cp_time_limit
    solver.parameters.num_search_workers = 8

    status = solver.Solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        # return nogood = exact assignment pattern
        ng = set((ri, d) for (ri, d), v in assign.items() if v == 1)
        return False, {'reason': 'SP-A infeasible (no schedule)', 'nogood': ng}

    # Extract schedule tasks
    tasks = []
    for (ri, rj), var in route_choice.items():
        if solver.Value(var) == 1:
            s = solver.Value(start[(ri, rj)])
            dur = DUR_SLOTS[(ri, rj)]
            e = s + dur
            tasks.append({'type': 'rake', 'ri': ri, 'route': rj, 'start': int(s), 'dur': int(dur), 'end': int(e),
                          'product': data['rakes'][ri]['product'], 'qty': data['rakes'][ri]['qty']})
    return True, {'schedule': tasks}

# ----------------------------
# Stage 3: SP-B (Pyomo LP) inventory checks on event timeline
# ----------------------------
def solve_sp_stock_pyomo(schedule_tasks, time_limit=10):
    dests = data['dests']
    stock_idx = [i for i, dd in enumerate(dests) if dd['type'] == 'stockpile']

    # Build event set from task start/end times
    events = set()
    for t in schedule_tasks:
        events.add(t['start']); events.add(t['end'])
    if not events:
        events = {0, horizon_slots}
    events = sorted(events)
    # Build intervals between events
    intervals = [(events[i], events[i+1]) for i in range(len(events)-1)]
    if not intervals:
        intervals = [(0, horizon_slots)]
    T = list(range(len(intervals)))

    model = pyo.ConcreteModel()
    model.P = pyo.Set(initialize=stock_idx)
    model.T = pyo.Set(initialize=T)

    model.I = pyo.Var(model.P, model.T, domain=pyo.NonNegativeReals)

    # Aggregate inflow/outflow per stockpile per interval
    inflow = defaultdict(float)
    outflow = defaultdict(float)

    for t in schedule_tasks:
        if t['type'] == 'rake':
            route = data['routes'][t['route']]
            dest = route['dest']
            if data['dests'][dest]['type'] == 'stockpile':
                # put full qty at the interval containing task end
                et = t['end']
                for ti, (a, b) in enumerate(intervals):
                    if a <= et <= b:
                        inflow[(dest, ti)] += t['qty']
                        break
        # If there were explicit stock->ship tasks they'd be processed here as outflows

    # Inventory balance constraints (simple, end-of-interval)
    model.cons = pyo.ConstraintList()
    for p in stock_idx:
        for ti in T:
            if ti == 0:
                prev_expr = 0.0
            else:
                prev_expr = model.I[p, ti-1]
            infl = inflow.get((p, ti), 0.0)
            out = outflow.get((p, ti), 0.0)
            model.cons.add(model.I[p, ti] >= prev_expr + infl - out)
            maxcap = data['dests'][p].get('max', None)
            if maxcap is not None:
                model.cons.add(model.I[p, ti] <= maxcap)

    # Objective dummy (feasibility)
    model.obj = pyo.Objective(expr=0.0, sense=pyo.minimize)

    solver_name, solver = choose_pyomo_solver(preferred='cplex', time_limit=time_limit)
    # Solve
    res = solver.solve(model, tee=False)
    term = res.solver.termination_condition
    if str(term) not in ('optimal', 'feasible'):
        return False, {'status': str(term)}
    return True, {'status': str(term)}

# ----------------------------
# Outer loop: decomposition driver
# ----------------------------
def decomp_main(max_iters=20):
    nogoods = []
    best_solution = None
    start_time = time.time()

    for it in range(max_iters):
        print("\n=== Iteration", it+1, "===")
        mp = solve_master_pyomo(nogoods, time_limit=10)
        if mp is None:
            print("Master returned no candidate (or infeasible). Terminating.")
            break
        print("Master assignment produced.")

        feasible_a, res_a = solve_sp_route(mp, cp_time_limit=10)
        if not feasible_a:
            print("SP-A infeasible:", res_a.get('reason'))
            ng = res_a.get('nogood')
            if ng:
                print("Adding nogood of size", len(ng))
                nogoods.append(ng)
            else:
                assign = mp['assign']
                ng2 = set((ri, d) for (ri, d), v in assign.items() if v == 1)
                nogoods.append(ng2)
            continue

        schedule = res_a['schedule']
        print("SP-A feasible. Schedule tasks:")
        for t in schedule:
            print(" ", t)

        feasible_b, res_b = solve_sp_stock_pyomo(schedule, time_limit=10)
        if not feasible_b:
            print("SP-B infeasible:", res_b)
            # crude nogood: forbid mp assignment pattern
            assign = mp['assign']
            ng2 = set((ri, d) for (ri, d), v in assign.items() if v == 1)
            print("Adding nogood for MP pattern (size)", len(ng2))
            nogoods.append(ng2)
            continue

        # All feasible -> success
        print("SP-B feasible. Found feasible end-to-end solution.")
        best_solution = {'mp': mp, 'schedule': schedule}
        break

    total = time.time() - start_time
    print("\nDecomposition finished in %.1f s" % total)
    return best_solution

# ----------------------------
# Main
# ----------------------------
if __name__ == "__main__":
    sol = decomp_main(max_iters=10)
    if sol:
        print("\nSOLUTION SUMMARY:")
        for t in sol['schedule']:
            if t['type'] == 'rake':
                print(f"Rake {data['rakes'][t['ri']]['id']} -> route {data['routes'][t['route']]['id']} start {t['start']} dur {t['dur']}")
    else:
        print("No feasible solution found.")
