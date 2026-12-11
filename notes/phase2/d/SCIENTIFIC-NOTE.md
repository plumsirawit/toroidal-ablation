# Branch D scientific note: Lie-group latent diffusion, D0 and D1

## Question

Does choosing a non-Euclidean Lie group for the latent space of an
autoencoder plus diffusion model improve image generation, when the latent
diffusion uses the group's own heat-kernel noise? The candidates are tori,
mixed R × T products and SU(2)⁴. The comparison holds dimension, parameter
counts, training exposure and NFE fixed.

## What was established

1. **The machinery is correct (D0).** Exact heat-kernel transitions and scores
   were implemented and verified against high-precision references, for R^r,
   T^k and SU(2) (the round S³, with a three-regime evaluation and a check to
   1e-11 relative error). So were the reverse samplers on all three. Oracle
   samplers reproduce the synthetic targets, and learned scores pass the gate.
   A negative D1 result therefore cannot be attributed to a broken SU(2) or
   torus implementation. Two caveats remain. The D0 gate turned out to be
   weakly discriminating. And learned R³ and T³ samplers misweight mixture
   components, as the strict moment checks show.

2. **No geometry beats R¹² end to end (D1).** On MNIST and Fashion-MNIST at
   d = 12, with 8 paired seeds, all 8 primary mean KID gains over R¹² are
   negative. Four are *harm supported*, one is *practical gain excluded*, and
   three are inconclusive with negative means. The secondary
   validation-selected endpoint agrees.

3. **Some of the cost seems to sit in the diffusion stage, not the
   representation.** SU(2)⁴ reconstructs MNIST as well as R¹² does, yet samples
   worse (*harm supported*). This is suggestive evidence that, at this scale,
   compact heat-kernel diffusion with a uniform terminal prior is harder for
   the score network to fit than an OU process. The lower precision and equal
   or higher recall of the compact arms are consistent with probability mass
   leaking into low-density regions of the decoder's input. Both points are
   hypotheses that D1 does not test directly.

4. **On these data, intrinsic torus noise and Euclidean noise on a cut chart
   could not be told apart.** The validation-only chart-cut control gave
   validation KID within estimator noise of the intrinsic torus pipelines. So
   the torus topology itself was neither a measurable help nor a measurable
   hindrance for the score model, given fixed codes.

## What was not established

- Equivalence. The inconclusive intervals are wide, and δ = 0.005 is at or
  below the noise floor of the estimator.
- Anything about spatial latents, conditioning or larger images (D2 and D3).
  Those are where group structure is most often argued to help: for example,
  per-site phases, equivariance, or periodic attributes in the data.
- Any mechanism. D1 compares complete pipelines.

## Implication for the program

Under the specification's §8 rule, a supported gain would have justified a
confirmation run. None was found, so D1 provides no candidate for a
confirmatory replication. D2 as specified (E12 versus M04 and Q12 on CIFAR-10
spatial latents) would therefore be exploratory, not confirmatory. It is
worth running only if the owner wants to test the spatial or conditional
hypothesis directly. Closing Branch D after D1 is also a defensible outcome.
That decision belongs to the owner.
