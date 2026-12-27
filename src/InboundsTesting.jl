"""
    InboundsTesting

Test utilities for checking that `@inbounds` at an indexing site removes the
bounds checks of everything the indexing calls, and that removing them does not
change any value.
"""
module InboundsTesting

using Test
using InteractiveUtils: code_llvm

export ProbeArray, checked, unchecked
export test_probe_elision, test_llvm_elision, test_unchecked_value, test_checks_kept
export test_no_probe_checks

"""
    ProbeArray(a::AbstractArray)

Wrap `a` and count every bounds check made against the wrapper. Bounds checks
are removed at compile time, so the count shows whether an `@inbounds` at an
indexing site reaches the accesses of this array.

Only checks that go through `checkbounds(Bool, ::ProbeArray, ...)` are counted;
for example, the axes checks of a broadcast are not.

Each `ProbeArray` has its own counter, so tests running concurrently do not
mix their counts.
"""
struct ProbeArray{T,N,A<:AbstractArray{T,N}} <: AbstractArray{T,N}
    a::A
    count::Base.RefValue{Int}
end

ProbeArray(a::AbstractArray) = ProbeArray{eltype(a),ndims(a),typeof(a)}(a, Ref(0))

Base.size(p::ProbeArray) = size(p.a)
Base.IndexStyle(::Type{<:ProbeArray}) = IndexCartesian()

function Base.checkbounds(::Type{Bool}, p::ProbeArray, I...)
    p.count[] += 1
    return checkbounds(Bool, p.a, I...)
end

Base.@propagate_inbounds function Base.getindex(p::ProbeArray{T,N}, I::Vararg{Int,N}) where {T,N}
    @boundscheck checkbounds(p, I...)
    return @inbounds p.a[I...]
end

# The index is passed as a single tuple so that these functions are compiled
# for the exact index types; a varargs signature may be compiled generically,
# with `A[I...]` as a dynamic call that keeps its bounds checks.
"""
    checked(A, I::Tuple)

Return `A[I...]`.
"""
@noinline checked(A, I::Tuple) = A[I...]

"""
    unchecked(A, I::Tuple)

Return `@inbounds A[I...]`.
"""
@noinline unchecked(A, I::Tuple) = @inbounds A[I...]

"""
    checked(A)

Return an array of `A[I...]` for every index `I` of `A`. Meant for
`@test unchecked(A) == checked(A)`: removing the bounds checks must not change
any value. The test is valid under every `--check-bounds` setting.
"""
checked(A) = map(I -> checked(A, Tuple(I)), CartesianIndices(A))

"""
    unchecked(A)

Return an array of `@inbounds A[I...]` for every index `I` of `A`. See
`checked(A)`.
"""
unchecked(A) = map(I -> unchecked(A, Tuple(I)), CartesianIndices(A))

"""
    count_checks(f, A, probes, I::Tuple)

Call `f(A, I)` and return the number of bounds checks made against the
`ProbeArray`s in `probes` during the call.
"""
count_checks(f, A, probes, I::Tuple) = count_checks(() -> f(A, I), probes)

"""
    count_checks(f, probes)

Call `f()` and return the number of bounds checks made against the
`ProbeArray`s in `probes` during the call.
"""
function count_checks(f, probes)
    foreach(p -> p.count[] = 0, probes)
    f()
    return sum(p -> p.count[], probes)
end

"""
    unelided_checks(A, I::Tuple)

Inspect the LLVM code of `@inbounds A[I...]` and return the remaining calls.
See [`remaining_calls`](@ref) for what is reported.

The result depends on the compiler version, and the calls are found by reading
the text of `code_llvm` output, whose format is not a stable interface.
"""
function unelided_checks(A, I::Tuple)
    llvm = sprint(io -> code_llvm(io, unchecked, (typeof(A), typeof(I)); debuginfo=:none))
    return remaining_calls(llvm)
end

"""
    remaining_calls(llvm::AbstractString)

Return the calls in a single function's LLVM code `llvm` that can check bounds even
under `@inbounds`, in the order they appear. There are three kinds:

- bounds checks that were not removed (see `is_bounds_error`), named by the
  call that throws;
- calls to Julia functions that were not inlined, by name. Such a function is
  compiled without the caller's `@inbounds`, so its checks always run;
- dynamic calls (see `is_dynamic_call`), as `"dynamic: <symbol>"`. The called
  method is also compiled without the caller's `@inbounds`.

On error paths (see `error_blocks`), code that runs only on the way to
throwing an error, only bounds checks are reported.

The calls are found in the text of `code_llvm` output, whose format is not a
stable interface, and the result depends on the compiler version.
"""
function remaining_calls(llvm::AbstractString)
    blocks = basic_blocks(llvm)
    error_paths = error_blocks(blocks)
    found_calls = String[]
    for (label, lines) ∈ blocks, line ∈ lines
        symbol = llvm_symbol(line)
        isnothing(symbol) && continue
        name = julia_function_name(symbol)
        if is_bounds_error(symbol, name)
            push!(found_calls, something(name, symbol))
        elseif label ∉ error_paths
            if !isnothing(name)
                push!(found_calls, name)
            elseif is_dynamic_call(symbol)
                push!(found_calls, "dynamic: " * symbol)
            end
        end
    end
    return found_calls
end

"""
    llvm_symbol(line)

The LLVM symbol of the function called in `line`, or `nothing` if `line`
contains no call.
"""
function llvm_symbol(line)
    m = match(r"call [^@\n]*@(\"[^\"]+\"|[\w.\$]+)\(", line)
    return isnothing(m) ? nothing : strip(m[1], '"')
end

"""
    julia_function_name(symbol)

The name of the Julia function called through the LLVM symbol `symbol`, or
`nothing` if `symbol` is not a compiled Julia function, for example a function
of the runtime.
"""
function julia_function_name(symbol)
    m = match(r"^(?:j|j1|japi1)_(.+)_\d+$", symbol)
    return isnothing(m) ? nothing : String(m[1])
end

"""
    is_bounds_error(symbol, name)

Check whether the call to the LLVM symbol `symbol` throws a bounds error.
`name` is the name of the Julia function that `symbol` belongs to, or `nothing`
if `symbol` is a runtime function. A call throws a bounds error in one of the
following ways:

- through a call to a runtime function `ijl_bounds_error…`, for example
  `ijl_bounds_error_unboxed_int`;
- through a call to `throw_boundserror`, for example from Base's `checkbounds`;
- through a call to the `BoundsError` constructor.

A `BoundsError` that is constructed without a call to its constructor is not
recognized.
"""
is_bounds_error(symbol, name) =
    startswith(symbol, "ijl_bounds_error") || name ∈ ("throw_boundserror", "BoundsError")

"""
    is_dynamic_call(symbol)

Check whether the call to the LLVM symbol `symbol` is a call whose target or
argument types are not known at compile time, in one of the following ways:

- through `ijl_apply_generic`, which chooses the method at run time;
- through `ijl_invoke`, which calls a known method with boxed arguments;
- through a built-in function `ijl_f_…` called with boxed arguments, for
  example `ijl_f_getfield`. Built-in functions that throw are excluded, since
  they appear only where an error is thrown.
"""
is_dynamic_call(symbol) = symbol ∈ ("ijl_apply_generic", "ijl_invoke") ||
    (startswith(symbol, "ijl_f_") && !occursin("throw", symbol))

"""
    basic_blocks(llvm)

The basic blocks of the LLVM code `llvm` of one function, in order, as pairs of
the block's label and its instructions. A basic block is a sequence of
instructions that is entered only at its first instruction and left only
through its last, a branch, `ret` or `unreachable`. An entry block without a
label is given the label `""`. Empty lines and comments are left out.
"""
function basic_blocks(llvm)
    blocks = Pair{String,Vector{String}}[]
    for line ∈ split(llvm, '\n')
        s = strip(line)
        if startswith(s, "define ")
            push!(blocks, "" => String[])
            continue
        end
        isempty(blocks) && continue
        label = match(r"^([\w.$\"-]+):", s)
        if !isnothing(label)
            # The entry block has no label unless the code gives it one.
            last(blocks) == ("" => String[]) && pop!(blocks)
            push!(blocks, String(label[1]) => String[])
        elseif !isempty(s) && !startswith(s, ";") && s != "}"
            push!(last(blocks).second, String(s))
        end
    end
    return blocks
end

"""
    error_blocks(blocks)

The labels of the blocks in `blocks`, as returned by `basic_blocks`, from which
no path reaches a `ret`: every path from them ends in `unreachable` or loops
without returning.

These blocks are the code that runs only on the way to throwing an error. The
compiler follows every call to a function that does not return, such as
`ijl_throw` or a helper that always throws, with `unreachable`. The blocks are
therefore found from the structure of the code alone, without knowing the
names of the functions that throw, and they include the code that builds the
error, such as the formatting of an error message.

The blocks are found by starting from every block that does not contain `ret`
and repeatedly removing those that can branch to a block outside the set. A
loop whose every exit leads to `unreachable` is kept.
"""
function error_blocks(blocks)
    successors = Dict(label => [String(m[1]) for line ∈ lines for m ∈ eachmatch(r"label %([\w.$\"-]+)", line)]
                      for (label, lines) ∈ blocks)
    returns(lines) = any(l -> startswith(l, "ret"), lines)
    ends_unreachable(lines) = any(==("unreachable"), lines)
    errors = Set(label for (label, lines) ∈ blocks
                 if !returns(lines) && (ends_unreachable(lines) || !isempty(successors[label])))
    changed = true
    while changed
        changed = false
        for label ∈ collect(errors)
            if any(∉(errors), successors[label])
                delete!(errors, label)
                changed = true
            end
        end
    end
    return errors
end

"""
    ELISION_ACTIVE

`true` when julia runs with the default `--check-bounds` setting. Under
`--check-bounds=yes` or `--check-bounds=no`, `@inbounds` has no effect and
only value assertions are meaningful.
"""
const ELISION_ACTIVE = Base.JLOptions().check_bounds == 0

const PROBE_CHECKS = (:unchecked, :checked)

"""
    test_probe_elision(f::Function, v, Is; checks_input=true, broken=false)
    test_probe_elision(A, probes, Is; checks_input=true, broken=false)

Count the bounds checks made by `A[I...]` against `ProbeArray`s, for every index
tuple `I` in `Is`. The first form tests `A = f(ProbeArray(v))`, where `f`
builds the array under test from its input, for example `v -> D*v`, and counts
the checks against that probe. The second form counts the checks against the
`ProbeArray`s in the collection `probes`, which `A` reads from; use it when a
probe is inside a tensor or a function, or when there are several.

For each `I`, test that

- `:unchecked`: `@inbounds A[I...]` makes no bounds check against the
  probes;
- `:checked`: when `checks_input` is true, `A[I...]` without `@inbounds` makes
  at least one. This shows that the probe sees the accesses, so that a count of
  zero under `@inbounds` means something. Pass `checks_input=false` where the
  input is not read through `checkbounds` (for example inside a broadcast), or
  not read at all at the tested indices.

The count measures whether `@inbounds` reaches the accesses, through every
function between the indexing site and the read. It does not depend on what the
compiler can optimize away: a check that is free for an `Array`, for example
because the compiler proves it always passes, is still reported, since it may
cost time for other array types. The count also catches code that removes
bounds checks the caller did not ask to remove (the `:checked` test).

Only checks against `ProbeArray`s are counted. Checks against other arrays,
such as a `view` created during the indexing, are not seen. Note also that
the probe changes may change what the compiler inlines.

`broken` names the tests known to fail: a collection of `:unchecked` and
`:checked`, `true` for `(:unchecked,)`, or `false` for none. They are recorded
as broken, and as errors if they pass.

When `ELISION_ACTIVE` is false, the tests are recorded as skipped.
"""
function test_probe_elision(A, probes, Is; checks_input=true, broken=false)
    b = broken_probe_checks(broken)
    if :checked ∈ b && !checks_input
        throw(ArgumentError("`broken` contains :checked, but `checks_input` is false"))
    end
    for I ∈ Is
        if ELISION_ACTIVE
            @test count_checks(unchecked, A, probes, I) == 0 broken=(:unchecked ∈ b)
            if checks_input
                @test count_checks(checked, A, probes, I) > 0 broken=(:checked ∈ b)
            end
        else
            @test_skip count_checks(unchecked, A, probes, I) == 0
        end
    end
end

function test_probe_elision(f::Function, v, Is; checks_input=true, broken=false)
    p = ProbeArray(v)
    test_probe_elision(f(p), (p,), Is; checks_input, broken)
end

function broken_probe_checks(broken)
    names = broken === true ? (:unchecked,) :
            broken === false ? () :
            Tuple(broken)
    for name ∈ names
        name ∈ PROBE_CHECKS || throw(ArgumentError(
            "unknown test $(repr(name)) in `broken`; expected one of $PROBE_CHECKS"))
    end
    return names
end

"""
    test_llvm_elision(A, Is; broken=false)

Test that the compiled code of `@inbounds A[I...]` contains no bounds check and
no call to a function that was not inlined, for the index tuples `I` in `Is`
(see `unelided_checks`). The compiled code depends only on the types of `A`
and `I`, so it is inspected once for each distinct index type in `Is`. The
inspection reads function names from the text of `code_llvm`, so it depends on
the format of that output.

With `broken=true` the test is recorded as broken, and as an error if it
passes.

When `ELISION_ACTIVE` is false, the test is recorded as skipped.
"""
function test_llvm_elision(A, Is; broken=false)
    for I ∈ unique(typeof, Is)
        if ELISION_ACTIVE
            @test unelided_checks(A, I) == String[] broken=broken
        else
            @test_skip unelided_checks(A, I) == String[]
        end
    end
end

"""
    test_unchecked_value(A, I::Tuple, expected; broken=false)

Test that `@inbounds A[I...] == expected`. `I` may be outside the bounds of
`A`, to show that `@inbounds` removes `A`'s own check, but only if `A[I...]`
then reads no memory at `I`. With `broken=true` the test is recorded as
broken, and as an error if it passes.

When `ELISION_ACTIVE` is false, the test is recorded as skipped.
"""
function test_unchecked_value(A, I::Tuple, expected; broken=false)
    if ELISION_ACTIVE
        @test unchecked(A, I) == expected broken=broken
    else
        @test_skip unchecked(A, I) == expected
    end
end

"""
    test_checks_kept(A, probes, I::Tuple; broken=false)

Test that `@inbounds A[I...]` still makes bounds checks against the
`ProbeArray`s in the collection `probes`. With `broken=true` the test is
recorded as broken, and as an error if it passes.

When `ELISION_ACTIVE` is false, the test is recorded as skipped.
"""
function test_checks_kept(A, probes, I::Tuple; broken=false)
    if ELISION_ACTIVE
        @test count_checks(unchecked, A, probes, I) > 0 broken=broken
    else
        @test_skip count_checks(unchecked, A, probes, I) > 0
    end
end

"""
    test_no_probe_checks(f, probes; broken=false)

Test that calling `f()` makes no bounds checks against the `ProbeArray`s in the
collection `probes`. With `broken=true` the test is recorded as broken, and as
an error if it passes.

When `ELISION_ACTIVE` is false, the test is recorded as skipped.
"""
function test_no_probe_checks(f, probes; broken=false)
    if ELISION_ACTIVE
        @test count_checks(f, probes) == 0 broken=broken
    else
        @test_skip count_checks(f, probes) == 0
    end
end

end
