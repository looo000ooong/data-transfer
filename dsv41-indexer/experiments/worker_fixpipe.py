import sys, torch, torch_npu
sys.path.insert(0, "/tmp/p12")
import probe_fixpipe as P
P.run(int(sys.argv[1]), 2)
print("done")
