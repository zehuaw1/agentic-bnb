"""Solve a MIP with HiGHS on one thread; report CPU time, nodes, LP iterations, gap."""
import sys
import time

import highspy


def solve(path, extra=None, opts=None, limit=600):
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", 1)
    h.setOptionValue("time_limit", float(limit))
    for k, v in (opts or {}).items():
        h.setOptionValue(k, v)
    h.readModel(path)
    if extra:
        extra(h)
    t0 = time.process_time()
    h.run()
    cpu = time.process_time() - t0
    i = h.getInfo()
    return dict(status=h.modelStatusToString(h.getModelStatus()), cpu=round(cpu, 2), obj=i.objective_function_value,
                bound=i.mip_dual_bound, gap=i.mip_gap, nodes=i.mip_node_count,
                lp_iters=i.simplex_iteration_count)


if __name__ == "__main__":
    print(solve(sys.argv[1], limit=float(sys.argv[2]) if len(sys.argv) > 2 else 600))
