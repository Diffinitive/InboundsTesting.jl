# InboundsTesting

Test utilities for checking that `@inbounds` at an indexing site removes the
bounds checks of everything the indexing calls, and that removing them does not
change any value. The package is meant for lazy array types, such as
applications of a `Diffinitive.LazyTensors.LazyTensor`, where `A[I...]` calls
through several layers of functions before it accesses the underlying data.

## Installation

InboundsTesting.jl requires Julia 1.13 or later and is not available in Julia's
General registry. The recommended installation method is to add the
Diffinitive registry once, then add InboundsTesting by name in your project's
active Julia environment.

```text
pkg> registry add https://github.com/Diffinitive/diffinitive_registry.git
pkg> add InboundsTesting
```

Alternatively, install directly from the repository URL.

```text
pkg> add https://github.com/Diffinitive/InboundsTesting.jl.git
```

## Usage

Each test takes the array under test, `A`, and a collection of index tuples
`Is`. Every test runs `A[I...]` or `@inbounds A[I...]` in a separately compiled
function for each `I`.

```julia
using Test
using InboundsTesting
using Diffinitive.LazyTensors

S = ScalingTensor(2.0, (5,))
v = rand(5)
Is = [(1,), (3,), (5,)]

@test unchecked(S*v) == checked(S*v)
test_probe_elision(v -> S*v, v, Is)
test_llvm_elision(S*v, Is)
```

- `@test unchecked(A) == checked(A)` tests that removing the bounds checks does
  not change any value. `checked(A)` and `unchecked(A)` index `A` at every one
  of its indices, without and with `@inbounds`.
- `test_probe_elision` wraps the input in a `ProbeArray`, which counts the
  bounds checks made against it. It tests that `@inbounds A[I...]` makes no
  check against the input, and that `A[I...]` makes at least one. The count
  shows whether `@inbounds` reaches the accesses of the input through every
  layer in between, whether or not the compiler could have removed the check
  for a plain `Array`.
- `test_llvm_elision` inspects the compiled code of `@inbounds A[I...]` and
  tests that it contains no bounds check, no call to a function that was not
  inlined, and no dynamic call. This also sees checks against arrays that are
  created during the indexing, such as a `view`, which a `ProbeArray` cannot
  see. The inspection reads the text of `code_llvm` output, so its result
  depends on the compiler version.

The two elision tests complement each other: the probe count does not depend
on the compiler's optimizations, and the inspection of the compiled code sees
every check, not only those against the input.

For an array that reads from several inputs, or from an input inside another
object, pass the probes yourself: `test_probe_elision(A, probes, Is)`, where
`A` is built from the `ProbeArray`s in `probes`. Use `checks_input=false` where
the input is not accessed through `checkbounds` at the tested indices.

Three further tests cover special cases:

- `test_unchecked_value(A, I, expected)` tests the value of `@inbounds A[I...]`
  at an index that may be outside the bounds of `A`, for arrays that access no
  memory at that index.
- `test_checks_kept(A, probes, I)` tests that `@inbounds A[I...]` still checks
  the bounds of the probes, for checks that must not be removed.
- `test_no_probe_checks(f, probes)` tests that calling `f()` makes no bounds
  check against the probes, for code that is expected to remove the checks
  itself, such as a `copyto!` method that indexes under `@inbounds`.

## Known failures and `--check-bounds`

Pass `broken` to record known failures as broken. They are reported as errors
once they pass, so the marker cannot outlive the problem.

`@inbounds` has no effect when Julia runs with `--check-bounds=yes` or
`--check-bounds=no`. The elision tests are then recorded as skipped. The value test is valid under every setting.

## Running the package's own tests

With the package's directory as the active project, run `Pkg.test()`.
