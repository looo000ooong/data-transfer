import json, sys
H, D = 32, 128
cases = [
    ("dec-64k", 1, 65536, 48.4),
    ("pre-16-4k", 16, 4096, 46.7),
    ("pre-128-8k", 128, 8192, 407.5),
    ("pre-512-16k", 512, 16384, 3098.3),
    ("pre-1024-16k", 1024, 16384, 6199.4),
]
for name, m, n, t in cases:
    useful = 2*m*n*H*D
    logits = m*n*4
    spec = {
        "label": name,
        "engine": "cube",
        "device": "950pr", "device_cores": 28, "cores": 28,
        "dtype": "bf16",
        "useful_ops": useful,
        "executed_ops": useful,
        "assumptions": [
            "C2 executes the full dense score GEMM: every (m,n,h) MAC is useful, no causal shortcut",
            "epilogue relu/mul/sum runs on AIV over UB and is not counted as Cube work",
            "HBM flows are the C2 pipeline: q/k/w read, logits write, mask read+write, topk read",
            "peak = 950PR 28 AIC bf16 Cube 378 TFLOPS (whitepaper Table 3-1)",
            "HBM peak 1.6 TB/s product spec, not measured",
        ],
        "resources": [{
            "name": "HBM",
            "payload_bytes": {
                "q_read": m*H*D*2,
                "k_read": n*D*2,
                "w_read": m*H*4,
                "logits_write": logits,
                "mask_read": logits,
                "mask_write": logits,
                "topk_read": logits,
            },
            "bandwidth_gbps": 1600,
            "basis": "official",
            "source": "Ascend 950PR product HBM 1.6 TB/s",
        }],
        "measured_time_us": t,
    }
    open(f".workspace/dsv41-indexer/runs/p7-roofline/{name}.json","w").write(json.dumps(spec, indent=2))
print("ok")
