from argparse import Namespace
from pathlib import Path
import subprocess
import sys
import os

parent_1_file_path = "data/test_data/Sb2.png"
parent_2_file_path = "data/test_data/Sb1.png"
morph_output_file_path = "morph_tester_eval.png"

env = os.environ.copy()
env["CUDA_LAUNCH_BLOCKING"] = "1"
env["TORCH_CUDNN_V8_API_ENABLED"] = "0"

if not Path(morph_output_file_path).is_file():
    worker_code = """
import sys
from argparse import Namespace
from src.face_morphing.libs import LIB_MorphGAN

params = Namespace(
Sb1=sys.argv[1],
Sb2=sys.argv[2],
Morph=sys.argv[3],
Alpha=float(sys.argv[4]),
)
LIB_MorphGAN.MorphFace(params)
"""

    subprocess.run(
        [
            sys.executable,
            "-c",
            worker_code,
            parent_1_file_path,
            parent_2_file_path,
            morph_output_file_path,
            "0.5",
        ],
        env=env,
        check=True,
    )