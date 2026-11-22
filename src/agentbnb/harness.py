"""Agent-in-the-loop SCIP harness. One SCIP run; pause every N nodes, dump state, wait, hot-reload the policy.

The policy is a Python file exposing
  separate(model, stats) -> [(coefs, lhs, rhs), ...]   coefs = [(transformed var, coef), ...]
  branch(model, stats, cands, sols) -> var or None
  probe(model, stats) -> dict                          (optional; written into each head.json)
  heuristic(model, stats) -> [solution, ...]           (optional) candidate solutions to submit; each is a dict
                                                       {original variable name or Variable: value}; variables
                                                       left out count as 0. SCIP checks each one (trySol) and
                                                       keeps it only if it is feasible.
SCIP calls separate() as a separator (every LP round, every node), branch() as a branching rule and
heuristic() as a primal heuristic after the LP of every node (return [] quickly when there is nothing to do).
Exceptions raised by the policy are recorded in stats["policy_errors"] and never stop the solve.

Per pause k writes OUT/dump_<k>/:
  head.json     nodes, open nodes, LP iterations, bounds, gap, solving time, agent counters, probe output
  stats.txt     full SCIP statistics (separators, heuristics, branching, LP, propagators)
  nodes.tsv     every node since last pause: number, depth, lowerbound, LP obj, n_frac, branching path
  open.tsv      open nodes: number, depth, lowerbound
  incumbent.tsv nonzero values of the best solution
then prints "PAUSED k" and waits until the file OUT/go_<k> exists, re-loads the policy file and resumes.
Written once (only when pausing): OUT/model.lp, OUT/rootlp.tsv (var, value, redcost), OUT/rootduals.tsv.
At the end writes OUT/final.json and prints "FINAL {...}".
limits/time bounds SCIP's solving time; time spent paused is not counted with --clock cpu.

Overhead accounting (final.json):
  hook_cpu_s      CPU seconds spent inside the policy's hooks, per hook. Hooks run in SCIP's process,
                  so this time is already inside SCIP's CPU-clock budget.
  pause_wall_s    wall-clock seconds the solve waited at each pause (the agent reading and editing).
                  This is the LLM's time; it is outside SCIP's budget.
With --log-cuts, every cut the policy returns is appended to OUT/cuts.jsonl (node, depth, LP violation,
whether SCIP accepted it, lhs, rhs, and coefficients by original variable name) for offline certification.

Pauses come either every N nodes (--pause-every N) or at fractions of the CPU budget (--pause-at 0.25,0.5,0.75,
the design's default: every policy gets the same three pauses however fast it processes nodes).

Usage:
  python -m agentbnb.harness INSTANCE --policy PATH.py --out DIR [--pause-every N | --pause-at F,F,...]
                             [--seed S] [--time-limit T] [--clock cpu|wall] [--log-cuts]
Before the policy is loaded, AGENTBNB_INSTANCE is set to the absolute instance path.
"""
import argparse
import importlib.util
import json
import os
import time
from pathlib import Path

from pyscipopt import SCIP_EVENTTYPE, SCIP_HEURTIMING, SCIP_RESULT, Branchrule, Eventhdlr, Heur, Model, Sepa


def load_policy(path):
    spec = importlib.util.spec_from_file_location("agent_policy", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Run:
    """Shared state for one solve: output dir, pause interval, counters, current policy module."""

    def __init__(self, out, pause_every, policy_path, log_cuts=False, pause_at=(), time_limit=None):
        self.out, self.pause_every, self.policy_path = out, pause_every, policy_path
        self.pause_at = sorted(pause_at)          # fractions of time_limit (CPU solving time)
        self.time_limit = time_limit
        self.pausing = bool(pause_every or pause_at)
        self.stats = dict(my_cuts=0, my_cut_rounds=0, my_branches=0, node_rows=[], root_done=False,
                          policy_errors=[], heur_calls=0, heur_submitted=0, heur_accepted=0)
        self.agent_sols = []     # (solving time, objective) of every agent solution SCIP accepted
        self.incumbents = []     # (solving time, objective) of every new best solution, from any source
        self.hook_cpu = {}       # hook name -> CPU seconds spent inside the policy
        self.pause_wall = []     # wall seconds waited at each pause
        self.cut_log = open(out / "cuts.jsonl", "w") if log_cuts else None
        self.policy = load_policy(policy_path)

    def guarded(self, fn, default, *a):
        t0 = time.process_time()
        try:
            return fn(*a)
        except Exception as e:  # agent code bugs must not kill the solve
            if len(self.stats["policy_errors"]) < 50:
                self.stats["policy_errors"].append(repr(e))
            return default
        finally:
            if getattr(fn, "__module__", None) == "agent_policy":  # count policy hooks, not SCIP getters
                name = fn.__name__
                self.hook_cpu[name] = self.hook_cpu.get(name, 0.0) + time.process_time() - t0

    def reload(self):
        try:
            self.policy = load_policy(self.policy_path)
        except Exception as e:  # keep the previous policy if the edited file does not load
            if len(self.stats["policy_errors"]) < 50:
                self.stats["policy_errors"].append("reload: " + repr(e))
            print("RELOAD_FAILED", repr(e), flush=True)


class AgentSepa(Sepa):
    def __init__(self, run):
        self.run = run

    def sepaexeclp(self):
        run, stats, out = self.run, self.run.stats, self.run.out
        m = self.model
        if not stats["root_done"] and m.getDepth() == 0 and run.pausing:
            with open(out / "rootlp.tsv", "w") as f:
                f.write("var\tvalue\tredcost\n")
                for v in m.getVars(transformed=True):
                    f.write(f"{v.name}\t{m.getSolVal(None, v):.6g}\t{run.guarded(m.getVarRedcost, float('nan'), v):.6g}\n")
            with open(out / "rootduals.tsv", "w") as f:
                f.write("cons\tdual\n")
                for c in m.getConss():
                    if c.getConshdlrName() != "linear":
                        continue
                    f.write(f"{c.name}\t{run.guarded(m.getDualsolLinear, float('nan'), c):.6g}\n")
            stats["root_done"] = True
        cuts = run.guarded(run.policy.separate, [], m, stats) or []
        added = 0
        for coefs, lhs, rhs in cuts:
            row = m.createEmptyRowSepa(self, "agent", lhs=lhs, rhs=rhs, local=False, removable=True)
            m.cacheRowExtensions(row)
            for v, a in coefs:
                m.addVarToRow(row, v, a)
            m.flushRowExtensions(row)
            ok = m.isCutEfficacious(row)
            if ok:
                m.addCut(row)
                added += 1
            if run.cut_log is not None:
                log_cut(run, m, coefs, lhs, rhs, ok)
            m.releaseRow(row)
        stats["my_cut_rounds"] += 1
        stats["my_cuts"] += added
        return {"result": SCIP_RESULT.SEPARATED if added else SCIP_RESULT.DIDNOTFIND}


def log_cut(run, m, coefs, lhs, rhs, accepted):
    """One JSON line per cut. Coefficients are keyed by original variable name (SCIP prefixes 't_')."""
    co = {}
    act = 0.0
    for v, a in coefs:
        name = v.name[2:] if v.name.startswith("t_") else v.name
        co[name] = co.get(name, 0.0) + float(a)
        act += float(a) * m.getSolVal(None, v)
    inf = m.infinity()
    viol = max((lhs - act) if lhs > -inf else 0.0, (act - rhs) if rhs < inf else 0.0)
    rec = dict(node=m.getCurrentNode().getNumber(), depth=m.getDepth(), accepted=bool(accepted), lp_violation=viol,
               lhs=None if lhs <= -inf else lhs, rhs=None if rhs >= inf else rhs, coefs=co)
    run.cut_log.write(json.dumps(rec) + "\n")


class AgentBranch(Branchrule):
    def __init__(self, run):
        self.run = run

    def branchexeclp(self, allowaddcons):
        run = self.run
        cands, sols, fracs, *_ = self.model.getLPBranchCands()
        v = run.guarded(run.policy.branch, None, self.model, run.stats, cands, sols)
        if v is None:
            return {"result": SCIP_RESULT.DIDNOTRUN}
        self.model.branchVar(v)
        run.stats["my_branches"] += 1
        return {"result": SCIP_RESULT.BRANCHED}

    # SCIP calls these when the node has no usable LP solution (e.g. an LP error after cuts) or on external
    # candidates. The policy only branches on LP solutions, so it steps aside and SCIP's own rules decide.
    # Without them SCIP aborts the whole solve with "branchexecps() is a fundamental callback".
    def branchexecps(self, allowaddcons):
        return {"result": SCIP_RESULT.DIDNOTRUN}

    def branchexecext(self, allowaddcons):
        return {"result": SCIP_RESULT.DIDNOTRUN}


class AgentHeur(Heur):
    """Submits the policy's candidate solutions to SCIP, which checks feasibility before keeping any."""

    def __init__(self, run):
        self.run = run
        self.orig = None

    def heurexec(self, heurtiming, nodeinfeasible):
        run, m = self.run, self.model
        if not hasattr(run.policy, "heuristic"):
            return {"result": SCIP_RESULT.DIDNOTRUN}
        run.stats["heur_calls"] += 1
        cands = run.guarded(run.policy.heuristic, [], m, run.stats) or []
        if self.orig is None:
            self.orig = {v.name: v for v in m.getVars(transformed=False)}
        found = False
        for cand in cands:
            sol = m.createSol(self)
            try:
                for key, val in cand.items():
                    if isinstance(key, str):  # original name -> the variable SCIP is solving with
                        if key not in self.orig:
                            continue
                        v = m.getTransformedVar(self.orig[key])
                    else:
                        v = key
                    if v.isActive():  # fixed or aggregated variables are implied by the active ones
                        m.setSolVal(sol, v, float(val))
            except Exception as e:
                run.stats["policy_errors"].append("heuristic solution: " + repr(e))
                m.freeSol(sol)
                continue
            run.stats["heur_submitted"] += 1
            obj = m.getSolObjVal(sol)
            if m.trySol(sol, printreason=False, completely=False, checkbounds=True, checkintegrality=True,
                        checklprows=True, free=True):
                run.stats["heur_accepted"] += 1
                run.agent_sols.append((round(m.getSolvingTime(), 2), obj))
                found = True
        return {"result": SCIP_RESULT.FOUNDSOL if found else SCIP_RESULT.DIDNOTFIND}


class Pauser(Eventhdlr):
    def __init__(self, run):
        self.run = run

    def eventinit(self):
        self.model.catchEvent(SCIP_EVENTTYPE.NODESOLVED, self)
        self.model.catchEvent(SCIP_EVENTTYPE.BESTSOLFOUND, self)
        self.next = self.run.pause_every

    def eventexec(self, event):
        m, every = self.model, self.run.pause_every
        if event.getType() == SCIP_EVENTTYPE.BESTSOLFOUND:
            self.run.incumbents.append((round(m.getSolvingTime(), 2), m.getSolObjVal(m.getBestSol())))
            return
        node = event.getNode()
        if self.run.pausing:
            try:
                vs, bs, ts = node.getParentBranchings() or ([], [], [])
                path = ";".join(f"{v.name}{'<=' if t == 1 else '>='}{b:g}" for v, b, t in zip(vs, bs, ts))
            except Exception:
                path = ""
            nfrac = m.getNLPBranchCands() if m.getLPSolstat() == 1 else -1
            lpobj = m.getLPObjVal() if m.getLPSolstat() == 1 else float("nan")
            self.run.stats["node_rows"].append(
                f"{node.getNumber()}\t{node.getDepth()}\t{node.getLowerbound():.6g}\t{lpobj:.6g}\t{nfrac}\t{path}")
        if every and m.getNNodes() >= self.next:
            self.next += every
            m.interruptSolve()
        elif self.run.pause_at and m.getSolvingTime() >= self.run.pause_at[0] * self.run.time_limit:
            self.run.pause_at.pop(0)
            m.interruptSolve()


def dump(run, m, k):
    stats = run.stats
    d = run.out / f"dump_{k}"
    d.mkdir(exist_ok=True)
    m.writeStatistics(str(d / "stats.txt"))
    (d / "nodes.tsv").write_text("node\tdepth\tlowerbound\tlpobj\tnfrac\tbranch_path\n" + "\n".join(stats["node_rows"]))
    stats["node_rows"] = []
    leaves, children, siblings = m.getOpenNodes()
    (d / "open.tsv").write_text("node\tdepth\tlowerbound\n" + "\n".join(
        f"{n.getNumber()}\t{n.getDepth()}\t{n.getLowerbound():.6g}" for n in list(leaves) + list(children) + list(siblings)))
    if m.getNSols():
        s = m.getBestSol()
        (d / "incumbent.tsv").write_text("var\tvalue\n" + "\n".join(
            f"{v.name}\t{m.getSolVal(s, v):.6g}" for v in m.getVars() if abs(m.getSolVal(s, v)) > 1e-9))
    policy = run.policy
    probe = run.guarded(policy.probe, {"error": "probe failed"}, m, stats) if hasattr(policy, "probe") else {}
    head = dict(pause=k, nodes=m.getNNodes(), open=m.getNNodesLeft(), lp_iters=m.getNLPIterations(),
                heur_calls=stats["heur_calls"], heur_submitted=stats["heur_submitted"],
                heur_accepted=stats["heur_accepted"], agent_solutions=run.agent_sols[-10:],
                dual=m.getDualbound(), primal=m.getPrimalbound(), gap=m.getGap(), solving_time=round(m.getSolvingTime(), 2),
                my_cuts=stats["my_cuts"], my_cut_rounds=stats["my_cut_rounds"], my_branches=stats["my_branches"],
                policy_errors=stats["policy_errors"][-10:], probe=probe,
                hook_cpu_s={h: round(t, 3) for h, t in run.hook_cpu.items()}, pause_wall_s=run.pause_wall)
    (d / "head.json").write_text(json.dumps(head, indent=1, default=str))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m agentbnb.harness", description=__doc__.split("\n")[0])
    ap.add_argument("instance", help="MPS/LP file readable by SCIP")
    ap.add_argument("--policy", required=True, help="policy .py file (re-loaded from this path at every pause)")
    ap.add_argument("--out", required=True, help="output directory (dumps, go files, final.json)")
    ap.add_argument("--pause-every", type=int, default=0, help="pause every N nodes; 0 = never pause (default)")
    ap.add_argument("--pause-at", default="", help="pause at these fractions of --time-limit (CPU), e.g. 0.25,0.5,0.75")
    ap.add_argument("--seed", type=int, default=0, help="randomization/randomseedshift (default 0)")
    ap.add_argument("--time-limit", type=float, default=60.0, help="limits/time in seconds (default 60)")
    ap.add_argument("--clock", choices=["cpu", "wall"], default="cpu", help="timing/clocktype (default cpu)")
    ap.add_argument("--log-cuts", action="store_true", help="append every policy cut to OUT/cuts.jsonl")
    a = ap.parse_args(argv)

    instance = Path(a.instance).resolve()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    os.environ["AGENTBNB_INSTANCE"] = str(instance)
    pause_at = [float(x) for x in a.pause_at.split(",") if x.strip()]
    if pause_at and a.pause_every:
        ap.error("use --pause-every or --pause-at, not both")
    run = Run(out, a.pause_every, str(Path(a.policy).resolve()), log_cuts=a.log_cuts, pause_at=pause_at,
              time_limit=a.time_limit)
    wall0, cpu0 = time.time(), time.process_time()

    m = Model()
    m.hideOutput()
    m.readProblem(str(instance))
    if run.pausing:
        m.writeProblem(str(out / "model.lp"))
    m.setParam("randomization/randomseedshift", a.seed)
    m.setParam("limits/time", a.time_limit)
    m.setParam("timing/clocktype", 1 if a.clock == "cpu" else 2)
    m.includeSepa(AgentSepa(run), "agentsepa", "agent cuts", priority=100000, freq=1, maxbounddist=1.0)
    m.includeBranchrule(AgentBranch(run), "agentbranch", "agent branching", priority=1000000, maxdepth=-1, maxbounddist=1.0)
    m.includeHeur(AgentHeur(run), "agentheur", "agent heuristic", "A", priority=1000, freq=1, freqofs=0,
                  maxdepth=-1, timingmask=SCIP_HEURTIMING.AFTERLPNODE)
    m.includeEventhdlr(Pauser(run), "pauser", "pauses and incumbent log")
    k = 0
    while True:
        m.optimize()
        if m.getStatus() != "userinterrupt":
            break
        k += 1
        dump(run, m, k)
        print("PAUSED", k, flush=True)
        go = out / f"go_{k}"
        t_pause = time.time()
        while not go.exists():
            time.sleep(0.3)
        run.pause_wall.append(round(time.time() - t_pause, 1))
        run.reload()

    stats = run.stats
    final = dict(status=m.getStatus(), primal=m.getPrimalbound(), dual=m.getDualbound(), gap=m.getGap(),
                 nodes=m.getNTotalNodes(), lp_iters=m.getNLPIterations(), solve_time=round(m.getSolvingTime(), 2),
                 pauses=k, my_cuts=stats["my_cuts"], my_branches=stats["my_branches"],
                 policy_errors=len(stats["policy_errors"]),
                 heur_calls=stats["heur_calls"], heur_submitted=stats["heur_submitted"],
                 heur_accepted=stats["heur_accepted"], agent_solutions=run.agent_sols, incumbents=run.incumbents,
                 primal_dual_integral=round(m.getPrimalDualIntegral(), 2),
                 hook_cpu_s={h: round(t, 3) for h, t in run.hook_cpu.items()},
                 hook_cpu_total_s=round(sum(run.hook_cpu.values()), 3),
                 pause_wall_s=run.pause_wall, pause_wall_total_s=round(sum(run.pause_wall), 1),
                 process_cpu_s=round(time.process_time() - cpu0, 2), total_wall_s=round(time.time() - wall0, 1),
                 seed=a.seed, time_limit=a.time_limit, clock=a.clock,
                 instance=instance.stem, policy=Path(a.policy).stem)
    if run.cut_log is not None:
        run.cut_log.close()
    (out / "final.json").write_text(json.dumps(final, indent=1))
    print("FINAL", final, flush=True)
    return final


if __name__ == "__main__":
    main()
