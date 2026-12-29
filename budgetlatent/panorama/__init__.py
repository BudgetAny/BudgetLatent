"""BudgetLatent on Iris-360 dev: 3200 x 1600 panoramas from text at any token budget, with one set of weights.

    layout     which parts of the canvas get 16, 32, 64 or 128 px tokens
    modules    the small U-shaped network that turns latents into mixed-size tokens and back
    model      Iris-360's transformer with that network around it; loading the weights
    sampling   the 50-step sampler at a token budget
    iris360    two details of the original pipeline: its prompt template and its seam-aware decoding

    from budgetlatent.panorama import PanoramaPipeline
    pipe = PanoramaPipeline.from_pretrained("BudgetAny/BudgetLatent-Iris-360-dev")
    pipe("a quiet alpine lake at dawn", budget=0.3, seed=7).save("lake.png")

The rest of the package (square images, FLUX.2 [klein] 4B and FLUX 3 Image Klein) does not depend on this folder.
"""
from .pipeline import PanoramaPipeline  # noqa: F401
