# Phase II Branch B implementation

The study compares three nonabelian groups to additive controls at the same
intrinsic dimension. Both tasks reuse the same partition of reverse-pair
groups. The vocabulary permutation and grouped split use separate random
streams. Coverage groups are selected greedily from the seeded order before
the split, removing previously covered task/component classes. The
manifest records each split's observed class counts, including any class
absent from validation or test. The encoder receives categorical IDs.

The frozen split has 10,155 training, 2,733 validation and 2,737 test
ordered pairs. The deterministic coverage pass selected 30 unordered
groups. The B-nc central labels −12 and +11 occur only in training.
The +12 central label occurs in training and test. B-add covers every
component class in each partition.

## Group operations and optimization

The coordinate orders are `(x1,y1,z)` for H3, `(x1,y1,z,u1,u2)` for
H3×R², and `(x1,x2,y1,y2,z)` for H5. In first-kind coordinates,
multiplication adds vectors and contributes half the Lie bracket to the
central coordinate. Inversion negates coordinates, and the Lie
exponential and logarithm are the coordinate identities. There are no
ambient matrix parameters.

The group-valued tables are persistent model parameters. Dense autodiff
first accumulates coordinate derivatives across all rows. The analytic
pullback gives the gradient in the orthonormal left-translated basis.
PyTorch Adam steps zeroed temporary increments with these gradients.
The increments share Adam's implementation and hyperparameters with the
real-valued network weights. Their moments and counters occupy separate
parameter states. The increments are composed on the right of the
persistent table values. Under zero bracket, the directly additive update
is ordinary dense Adam. No separate optimizer updates the persistent
nonabelian coordinates. Unused rows still receive dense moment decay.

The 27-test [correctness transcript](../../../results/phase2/b/correctness.log)
includes FP64 algebra and matrix checks, analytic/autodiff/finite-difference
gradient comparisons, zero-bracket full-trajectory equivalence, exact
arithmetic oracles, fit-only split access, eager and CUDA graph equivalence,
and exact CPU and CUDA checkpoint continuation. The scalar finite
difference error was at most 1.84e-10, and the maximum tested associativity
error was 1.78e-15. The 360-step CUDA eager and two-stream trajectories
agreed exactly for the tested additive and rank-two models. No cross-device
bitwise replay is assumed.

The pre-freeze engineering checks replaced nondeterministic CUDA median
indices with a sorted lower median for Jacobian reporting. In a train-only
sanity check, R3 reached 75% on 32 B-add pairs at 1,500 steps. A separate
12-pair check at 2,000 steps reached exact memorization for all ten
task/group variants. These diagnostics used no study validation to select
architecture or training settings.

## Run and packet format

The reference uses independent eager updates. The CUDA path captures ten
ordinary sequential updates per graph, using independent model, Adam,
minibatch, capture and stream state per seed. A group shares the device and
training-phase elapsed time. The two 1,200-update pilots measured
[six streams](../../../results/phase2/b/pilot-six.json) and
[twelve streams](../../../results/phase2/b/pilot-twelve.json). Six streams
had lower peak reserved memory (2,206 MiB in the pilot). Across the
measured width-128 cells, the throughput ranges overlapped. The frozen
group size is six. Pilot GPU timings include normal shared-host variation.

The [manifest](../../../results/phase2/b/manifest.json) and
[120-run plan](../../../results/phase2/b/plan.json) were frozen from
revision `acd4ddb` on 10 December 2026. The manifest records runtime, FP32 settings,
source hashes, initialization streams, pair IDs and order hashes. Main and
diagnostic curves record full train/validation evaluation every 200 updates.

`phase2-b-first-kind-v1` packets contain the complete model, real and
left-basis Adam moments and steps, the successful update cursor, frozen
seeds and hashes, metrics, and validation selection. A crash resumes from
the latest committed milestone and its linked best snapshot. Material
training source files are checked against the manifest. Old attempts remain
archived. The long-horizon width-128 runs link to their primary checkpoint
prefix and continue with the same optimizer state and sampler sequence.

The bounded diagnostic gate is evaluated at the task level after all main
runs resolve. Any primary group mean training joint accuracy below 80%, or
either Euclidean mean validation joint accuracy below 50%, triggers the
specified matched d=3 cohorts. The diagnostic uses validation only.

## Access

The durable run root on willbanks is
`/var/tmp/toroidal-ablation-phase2b-spongn`. Raw data, checkpoints, plots,
and machine-readable diagnostics are stored under that root.

To export the complete archive from the workstation:

```bash
scp -r willbanks:/var/tmp/toroidal-ablation-phase2b-spongn ./phase2b-archive
```

To resume the frozen controller from the repository after confirming its
current service has stopped:

```bash
export PHASE2B_TRAIN_PYTHON=/tmp/toroidal-ablation-cuda-venv/bin/python
export PHASE2B_ANALYSIS_PYTHON=/tmp/toroidal-ablation-venv/bin/python
bash scripts/run_phase2_b.sh /var/tmp/toroidal-ablation-phase2b-spongn cuda
```

The status command uses the same CLI with `status --root` and the
archive path. The controller completes all training and the triggered
validation diagnostic before accessing the main test partition.

The recorded launch used the user service `toroidal-phase2b-spongn`.
The freeze command is in the manifest. For a new reproduction, use that
command with a fresh root and the recorded CUDA/PyTorch build. Use a
separate checkout for the controller if preserving the published report
in this checkout.
