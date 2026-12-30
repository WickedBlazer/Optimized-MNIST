"""Follow-up to the single-seed pilot. See PLAN.md for the locked comparisons."""

from collective.generative.study import HERE, run

if __name__ == "__main__":
    run(range(3881, 3889), HERE / "confirmation.json", True)
