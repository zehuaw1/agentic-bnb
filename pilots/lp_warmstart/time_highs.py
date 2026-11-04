"""Time one HiGHS solve. Usage: python time_highs.py INSTANCE.mps [option=value ...]  (e.g. solver=ipm)"""
import sys, time, highspy
h = highspy.Highs(); h.setOptionValue("output_flag", False); h.readModel(sys.argv[1])
for kv in sys.argv[2:]:
    k, v = kv.split("="); 
    try: v = int(v)
    except ValueError:
        try: v = float(v)
        except ValueError: pass
    h.setOptionValue(k, v)
t = time.time(); h.run(); dt = time.time() - t
info = h.getInfo()
print(f"{dt:.2f}s", h.modelStatusToString(h.getModelStatus()), repr(info.objective_function_value), info.simplex_iteration_count, info.ipm_iteration_count, h.getLp().num_row_, h.getLp().num_col_, h.getNumNz())
