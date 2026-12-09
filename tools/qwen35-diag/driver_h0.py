import sys
sys.argv = ["x", "/home/dyad/runs/gdn/w_gdnonly.txt"]
import gdn_numpy as g
lg = g.run("engine", 0, "strided", [760, 6511, 314, 9338, 369])
print("argmax", int(lg.argmax()), "L", float(lg.max()), "11751", float(lg[11751]))