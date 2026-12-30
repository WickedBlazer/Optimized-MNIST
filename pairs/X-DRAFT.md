# Draft thread

Attach [the graphic](../ten.png) to the first post. The thread is unpublished.

**1/4**

I tried an inverse problem on @SolsticeEm73365’s 147-byte variant of @MilesCranmer’s MNIST program. Can you change one measurement and make every digit win?

Yes, if you engineer the starting image. All ten examples even round to the same 8-bit file.

https://x.com/MilesCranmer/status/2137236204248764563

**2/4**

The last two weight bytes give each class a slope. Hold the first 52 features fixed and each score is a line in one scalar T. Lowest wins.

We fitted the gray levels of a 3 so that as T rises, the model reads

9 → 4 → 2 → 8 → 5 → 0 → 1 → 7 → 6 → 3.

**3/4**

The tricky part was finding real-valued pixels for that whole path. The model is quadratic in pixels. A right inverse and a contraction bound certify a continuous family. Even the row and column sums stay fixed.

The initial fit changed 176 of 177 ink pixels after rounding.

**4/4**

How typical is this? We tried symmetric edits of at most ¼ gray level around 3,983 original training 3s and 9s. With the feature, ink and moment constraints, only one image allowed a switch. It was 5 versus 3.

The gap to the next class matters as much as the slope.
