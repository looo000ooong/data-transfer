import sys, torch, torch_npu
sys.path.insert(0, "/tmp/p12")
import probe_rowouter2 as P
P.run(2, 2)
print("done")
