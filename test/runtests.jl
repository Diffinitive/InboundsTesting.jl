using Test
using InboundsTesting
using InboundsTesting: remaining_calls, error_blocks, basic_blocks, unelided_checks
using InteractiveUtils: code_llvm

llvm(f, types) = sprint(io -> code_llvm(io, f, types; debuginfo=:none))

struct CustomRange
    r::UnitRange{Int}
end
Base.@propagate_inbounds function get_custom(x::CustomRange, i::Int)
    @boundscheck i ∈ x.r || throw(BoundsError(x, i))
    return i
end
custom_checked(x, i) = get_custom(x, i)
custom_unchecked(x, i) = @inbounds get_custom(x, i)

@noinline fail_size(n) = throw(ArgumentError("bad size $n"))
helper_checked(v, n) = (n > 3 || fail_size(n); v[1])
helper_unchecked(v, n) = (n > 3 || fail_size(n); @inbounds v[1])

message_checked(v, n) = (n > 3 || throw(ArgumentError("bad size $n, $(length(v))")); v[1])
message_unchecked(v, n) = (n > 3 || throw(ArgumentError("bad size $n, $(length(v))")); @inbounds v[1])

@noinline first_element(v) = v[1]
calls_noinline(v) = @inbounds first_element(v)

# An array whose `getindex` calls a function that is not inlined.
struct NoinlineArray <: AbstractVector{Float64}
    v::Vector{Float64}
end
Base.size(a::NoinlineArray) = size(a.v)
Base.@propagate_inbounds Base.getindex(a::NoinlineArray, i::Int) = first_element(a.v) + a.v[i]

@testset "InboundsTesting" begin
    @testset "remaining_calls" begin
        V = Vector{Float64}
        @test remaining_calls(llvm(custom_checked, (CustomRange, Int))) == ["BoundsError"]
        @test remaining_calls(llvm(custom_unchecked, (CustomRange, Int))) == String[]

        # A throwing helper is an error path whatever its name.
        @test remaining_calls(llvm(helper_checked, (V, Int))) == ["throw_boundserror"]
        @test remaining_calls(llvm(helper_unchecked, (V, Int))) == String[]

        # So is the formatting of an error message.
        @test remaining_calls(llvm(message_checked, (V, Int))) == ["throw_boundserror"]
        @test remaining_calls(llvm(message_unchecked, (V, Int))) == String[]

        @test remaining_calls(llvm(calls_noinline, (V,))) == ["first_element"]
    end

    @testset "error_blocks" begin
        # `L2` loops and ends in `unreachable`; `L3` returns.
        code = """
        define double @f(i64 %0) {
        top:
          br i1 %c, label %L2, label %L3
        L2:                                               ; preds = %top, %L2
          call void @j_format_1(i64 %0)
          br i1 %d, label %L2, label %L4
        L4:                                               ; preds = %L2
          call void @j_fail_2(i64 %0)
          unreachable
        L3:                                               ; preds = %top
          ret double 1.0
        }
        """
        blocks = basic_blocks(code)
        @test first.(blocks) == ["top", "L2", "L4", "L3"]
        @test error_blocks(blocks) == Set(["L2", "L4"])
        @test remaining_calls(code) == String[]
    end

    @testset "unelided_checks" begin
        @test unelided_checks([1., 2, 3], (2,)) == String[]
        @test unelided_checks(NoinlineArray([1., 2, 3]), (2,)) == ["first_element"]
    end

    @testset "test_no_probe_checks" begin
        p = ProbeArray([1., 2, 3])
        @test InboundsTesting.count_checks(() -> p[2], (p,)) == 1
        @test InboundsTesting.count_checks(() -> (@inbounds p[2]), (p,)) == 0
        test_no_probe_checks(() -> (@inbounds p[2]), (p,))
        test_no_probe_checks(() -> p[2], (p,); broken=true)
    end
end
