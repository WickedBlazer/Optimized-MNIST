"""NumPy-only prediction for one image or a batch, any MNIST intensity scale."""


def classifier(size=45):
    """Create once and reuse. 45 preserves the published key. 42, 52 and 105 retrain it."""
    if size == 45:
        from . import lossless

        scores = lossless.build()

        def predict(image):
            return scores(image).argmin(axis=-1)
    elif size in (42, 52, 105):
        from . import compact

        scores = compact.build(compact.payload(size))

        def predict(image):
            return scores(image).argmax(axis=-1)
    else:
        raise ValueError("Choose a weight file size of 42, 45, 52 or 105")
    predict.cache_bytes = scores.cache_bytes
    return predict
