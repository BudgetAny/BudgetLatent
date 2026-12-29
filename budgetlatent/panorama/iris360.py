"""Two details of Iris-360's own pipeline that its weights expect: the prompt template and the seam-aware decoding.

Re-implemented after Sperid Labs' iris-360 (https://github.com/speridlabs/iris-360). Unlike the rest of this repository,
this file is therefore under the Iris 360 DEV Noncommercial Open Weights License Agreement (LICENSE-IRIS-360.md in this
folder): noncommercial use only.
"""
import re

import torch

PREFIX = "A seamless 360-degree equirectangular panorama of "
SUFFIX = ", with continuous left-right wrap, a stable horizon, natural lighting, and detailed textures."
NO_PEOPLE = "No people are present anywhere in the space."
OTHER_PREFIXES = (
    "A 360-degree panorama of ",
    "A high-quality 360-degree panorama of ",
    "A complete equirectangular 360 scene: ",
    "A panoramic 360-degree environment of ",
    PREFIX,
)

REPEATED = 2                            # columns of the canvas that repeat the first ones
CONTEXT = 16                            # columns from the other side of the seam that the decoder sees


def prompt_template(prompt, people=False):
    """The text the model was trained on: the prompt inside a fixed sentence and, unless `people`, a sentence that says
    that nobody is there, at the end of the first paragraph."""
    text = " ".join(prompt.split())
    if text.startswith(PREFIX) and text.endswith(SUFFIX):            # it is in the template already
        return text
    if text and not people and NO_PEOPLE.rstrip(".") not in text:
        first, *rest = re.split(r"\s*\n[ \t]*\n\s*", prompt.strip(), maxsplit=1)
        end = "" if re.search("[.!?][\"'\u201d\u2019)\\]]*$", first) else "."
        text = " ".join(" ".join([first + end, NO_PEOPLE, *rest]).split())
    typed = next((p for p in OTHER_PREFIXES if text.startswith(p)), "")
    text = text[len(typed):].rstrip(".!?").rstrip()
    return PREFIX + text + SUFFIX if text else PREFIX.removesuffix(" of ") + SUFFIX


@torch.inference_mode()
def decode_panorama(vae, z):
    """Latents (1, 100, 202, 128) -> picture (1, 3, 1600, 3200) in [-1, 1] whose left and right edges meet: decoded with
    some columns from the other side of the seam, then the repeated columns are blended into the first ones."""
    ring = z.shape[2] - REPEATED
    z = torch.cat((z[:, :, ring - CONTEXT:ring], z, z[:, :, REPEATED:REPEATED + CONTEXT]), dim=2)
    x = vae.decode(z)[..., 16 * CONTEXT:16 * (CONTEXT + ring + REPEATED)]
    n = 16 * REPEATED
    a = torch.arange(n, device=x.device, dtype=x.dtype) / n
    return torch.cat((x[..., -n:] * (1 - a) + x[..., :n] * a, x[..., n:16 * ring]), dim=-1).clamp(-1, 1)
