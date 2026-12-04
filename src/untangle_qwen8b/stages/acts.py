"""Stage 2a: record the image-token notes entering L1 and L2 for every version of every scene.

One picture per pass (a picture's place in a batch changes the rounding). The clean picture goes through twice; the
two passes must agree exactly. Activations are large (about 21 MB per scene for 8B), so they are kept outside the
downloaded results, one file per scene; the results hold only the per-chunk checks.
"""

import numpy as np
import torch

from untangle_qwen8b import files, paths
from untangle_qwen8b.data import dataset
from untangle_qwen8b.data.squares import square_masks
from untangle_qwen8b.model.hooks import record
from untangle_qwen8b.model.prompt import batch_inputs, image_positions, prompt_text
from untangle_qwen8b.settings import OBJECTS
from untangle_qwen8b.stages import common

STAGE = "acts"


def scene_file(model: str, scene_id: int):
    return paths.ACTS / model / OBJECTS.name / f"scene_{scene_id:04d}.npz"


def main() -> None:
    args = common.parser("record the image-token notes entering the edit layers").parse_args()
    ctx = common.Context.load(args.model)
    layers = sorted(set(common.chosen_layers(args.model)))
    scenes = common.stage_scenes()

    def handle(scene, offset):
        images = [dataset.load_image(p, OBJECTS) for p in scene.pictures]
        prompt = prompt_text(ctx.processor, scene.clean.question, OBJECTS.prefill)
        passes = []
        for image in [images[0], images[0]] + images[1:]:
            inputs = batch_inputs(ctx.processor, prompt, [image], ctx.model.device)
            passes.append(record(ctx.model, inputs, image_positions(ctx.model, inputs["input_ids"]), layers))
        repeat_gap = max(float((passes[0][layer] - passes[1][layer]).abs().max()) for layer in layers)
        kept = [passes[0]] + passes[2:]
        arrays = {f"h{layer}": torch.cat([p[layer] for p in kept]).to(torch.float16).numpy() for layer in layers}
        nonfinite = sum(int((~np.isfinite(a.astype(np.float32))).sum()) for a in arrays.values())
        arrays["types"] = np.stack([square_masks(images[0], img, p.objects).types() for img, p in zip(images, scene.pictures)])
        arrays["scene_id"] = np.array(scene.scene_id)
        files.write_npz(scene_file(args.model, scene.scene_id), arrays)
        return {"chunk": [{"scene_id": scene.scene_id, "split": scene.split, "layers": " ".join(map(str, layers)),
                           "repeat_gap": repeat_gap, "nonfinite": nonfinite}]}

    def also_needed(k: int) -> bool:
        return all(scene_file(args.model, s.scene_id).exists() for s in common.chunks(scenes)[k])

    common.run_chunks(STAGE, args, scenes, handle, also_needed)


if __name__ == "__main__":
    main()
