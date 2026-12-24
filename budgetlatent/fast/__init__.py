"""Hopper inference for FLUX.2 [klein] 4B. CPU layout tests can run without GPU packages."""

__all__ = ["BudgetLatentRunner"]


def __getattr__(name):
    if name == "BudgetLatentRunner":
        from .runner import BudgetLatentRunner
        return BudgetLatentRunner
    raise AttributeError(name)
