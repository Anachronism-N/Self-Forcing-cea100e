from safetensors.torch import load_file
import sys

ckpt_path = "wan_models/wan_models/Wan2.1-T2V-14B-StepDistill-CfgDistill-Lightx2v/distill_models/distill_model.safetensors"
try:
    sd = load_file(ckpt_path)
    print("Keys in checkpoint:", list(sd.keys())[:10])
except Exception as e:
    print(e)
