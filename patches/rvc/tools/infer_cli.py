import argparse
import os
import sys

# Parse device early, before any torch imports
_parser = argparse.ArgumentParser(add_help=False)
_parser.add_argument("--device", type=str, default=None)
_early_args, _ = _parser.parse_known_args()

# Force MPS fallback and override device before torch/Config loads
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
os.environ["OBJC_DISABLE_INITIALIZE_FORK_SAFETY"] = "YES"
_rvc_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("weight_root", os.path.join(_rvc_root, "assets", "weights"))
os.environ.setdefault("index_root", os.path.join(_rvc_root, "logs"))
if _early_args.device == "cpu":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["RVC_FORCE_CPU"] = "1"

now_dir = os.getcwd()
sys.path.append(now_dir)
from dotenv import load_dotenv
from scipy.io import wavfile

from configs.config import Config
from infer.modules.vc.modules import VC


def arg_parse() -> tuple:
    parser = argparse.ArgumentParser()
    parser.add_argument("--f0up_key", type=int, default=0)
    parser.add_argument("--input_path", type=str, help="input path")
    parser.add_argument("--index_path", type=str, help="index path")
    parser.add_argument("--f0method", type=str, default="harvest", help="harvest or pm")
    parser.add_argument("--opt_path", type=str, help="opt path")
    parser.add_argument("--model_name", type=str, help="store in assets/weight_root")
    parser.add_argument("--index_rate", type=float, default=0.66, help="index rate")
    parser.add_argument("--device", type=str, help="device")
    parser.add_argument("--is_half", type=bool, help="use half -> True")
    parser.add_argument("--filter_radius", type=int, default=3, help="filter radius")
    parser.add_argument("--resample_sr", type=int, default=0, help="resample sr")
    parser.add_argument("--rms_mix_rate", type=float, default=1, help="rms mix rate")
    parser.add_argument("--protect", type=float, default=0.33, help="protect")

    args = parser.parse_args()
    sys.argv = sys.argv[:1]

    return args


def main():
    load_dotenv()
    args = arg_parse()
    config = Config()
    if args.device:
        config.device = args.device
        config.is_half = False  # CPU doesn't benefit from half precision
    if args.is_half is not None:
        config.is_half = args.is_half
    vc = VC(config)
    vc.get_vc(args.model_name)
    index_path = args.index_path if args.index_path and args.index_path != "none" else ""
    _, wav_opt = vc.vc_single(
        0,
        args.input_path,
        args.f0up_key,
        None,
        args.f0method,
        index_path,
        None,
        args.index_rate,
        args.filter_radius,
        args.resample_sr,
        args.rms_mix_rate,
        args.protect,
    )
    wavfile.write(args.opt_path, wav_opt[0], wav_opt[1])


if __name__ == "__main__":
    main()
