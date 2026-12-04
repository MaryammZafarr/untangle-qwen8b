"""Fix L1 and L2 without a sweep: the bridge run uses the team's 4B layers (README note 5)."""

from untangle_qwen8b import files
from untangle_qwen8b.stages import common


def main() -> None:
    parser = common.parser("write a fixed layer choice")
    parser.add_argument("--layers", type=int, nargs=2, required=True)
    args = parser.parse_args()
    first, second = args.layers
    files.write_json(common.stage_folder("layersweep", args.model) / "choice.json",
                     {"L1": first, "L2": second, "fixed": "the team's 4B layers (README note 5)"})
    print(f"layers fixed for {args.model}: L1 {first}, L2 {second}")


if __name__ == "__main__":
    main()
