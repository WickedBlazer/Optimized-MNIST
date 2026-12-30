# Draft thread

**1/3**

I studied two weight bytes in @SolsticeEm73365’s 147-byte variant of @MilesCranmer’s MNIST classifier.

They control a signal that separates 3s from 9s. Shift a digit 2 pixels down and 4 left and the ranking survives. Go 4 right instead and it almost reverses.

**2/3**

Diagonal edges vote with opposite signs in alternating bands. Moving the digit changes which bands the edges land in.

On 3,983 MNIST training images, the predicted ranking AUC was .997 left and .021 right. Measured on the shifted digits, it was .997 and .024.

**3/3**

That’s one signal. Only 275 of the 3,983 right-shifted digits got the opposite 3-or-9 label.

Back on centered images, replacing just that signal with a 4-bit edge estimate kept 19,946 of 20,000 decisions. The other contributions stayed exact.

## Posting notes

Unpublished. Quote [Cranmer’s post](https://x.com/MilesCranmer/status/2137236204248764563) and credit [the 147-byte reply](https://x.com/SolsticeEm73365/status/2137307196853739661). Use two-moves.png. The audit split was withheld from this analysis during development but may have been used to fit the published model. Include this caveat in any accompanying write-up.

**Alt text**

Two copies of MNIST training image 195, a 9, moved two pixels down and four left or right. The same edges fall into different diagonal bands. Teal favors 9 and orange favors 3. The two forecasts for the signed signal are −9.00 and +2.97. The measured values are −8.78 and +3.24. Replacing just that signal in the original scores gives 9 and 3. The example was chosen to illustrate a flip. On 3,983 images the signal’s left and right ranking AUCs were .997 and .024.
