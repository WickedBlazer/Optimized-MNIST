# One stroke, opposite changes

![Two edge pixels on a handwritten 1 lose and gain ink as it moves right. Changing signs reverses the modeled correlation and reduces the mean number of recovered letters from 924.6 to 764.1.](signs.png)

**Figure.** A and B mark two sides of a selected handwritten 1. Red and green show the predicted loss and gain of ink for a small rightward shift. Under smooth random motion, their modeled correlation changes from −0.82 to +0.82 when gradient signs are flipped. Keeping the original signs recovered **160.5 more letters on average** than the strongest of four sign controls. Each development draw used three examples per digit **plus** measured class means and within-frequency covariances from 20,000 training images. Each guess targets a letter in a classifier key.

[PDF](signs.pdf) · [Experiment and caveats](README.md) · [Reproduce](figure.py) with `python -m collective.generative.figure` from the repository root.

MNIST training row 8180 comes from the sample drawn with seed 3887. Pixels A and B are at zero-based row 14 and columns 12 and 15. The control flips whole gradients into a common half-plane along the down-right diagonal. It preserves every absolute pairwise pixel covariance. The top maps give local derivatives. The middle values use the two-dimensional motion model, and the bottom comparison uses correlations across entire images.
