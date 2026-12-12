# Why use periodic coordinates in a transformer?

The model receives anonymous tokens representing four vectors and predicts the coordinates of their sum. Two models have the same number of intrinsic coordinates per token. One uses only real coordinates and the other makes some of its coordinates periodic. The modular tasks wrap around after five classes. The ordinary rank-three task uses the same inputs but keeps the full sum. This distinguishes the tasks that have periodic targets from the matched ordinary target.

A hand-set toroidal sum can solve the modular arithmetic exactly. During training, the model sees categorical tokens and must learn its own representation. The hand-set construction verifies that the target admits a periodic representation. It does not establish that the transformer discovers one.

The first tranche uses validation only. Its role is to establish whether this CPU implementation can run the specified comparison and whether the models show enough training fit to make the eventual comparison interpretable. A geometry advantage requires held-out comparisons under the planned uncertainty and practical-gain criteria.
