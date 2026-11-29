using Test, Tenferro
const RustCall = Tenferro.RustCall

# An aggregate RustCall has no layout assertion for.
struct UnregisteredPair
    a::Int64
    b::Int64
end

# The `FFIByValue` result types RustCall generated for `RustCrate`.
function bridge_result_types()
    types = DataType[]
    for name in names(Tenferro.RustCrate; all=true)
        T = isdefined(Tenferro.RustCrate, name) ? getfield(Tenferro.RustCrate, name) : nothing
        T isa DataType && T <: RustCall.FFIByValue && parentmodule(T) === Tenferro.RustCrate && push!(types, T)
    end
    return types
end

@testset "RustCall decides the by-value check of bridge results at compile time" begin
    types = bridge_result_types()
    # Every `Result`-returning bridge method has one; the eager graph alone has dozens.
    @test length(types) > 50
    @test Tenferro.RustCrate.CResult_EagerGraph_input_array in types
    plain = Tuple{Ptr{Nothing},Ptr{UInt8},UInt64,Int32}
    for T in types
        # RustCall (>= 0.10.7) folds the whole check to `nothing`; Tenferro adds no method.
        @test which(RustCall.ffi_check_by_value_signature, Tuple{Type{T},Type{plain}}).module === RustCall
        # The check compiles to a bare `return nothing`: no registry read is left at run time.
        ci, rt = only(code_typed(RustCall.ffi_check_by_value_signature, (Type{T}, Type{plain})))
        @test rt === Nothing
        @test length(ci.code) == 1 && ci.code[1] == Core.ReturnNode(nothing)
        @test RustCall.ffi_check_by_value_signature(T, plain) === nothing
    end
    # An unregistered aggregate argument is still refused.
    @test_throws RustCall.RustError RustCall.ffi_check_by_value_signature(first(types), Tuple{Ptr{Nothing},UnregisteredPair})
end

@testset "bridge calls work through the compile-time check" begin
    ctx = EagerContext()
    x = EagerTensor(ctx, [1.0 2.0; 3.0 4.0])
    @test Array(x .+ x) == [2.0 4.0; 6.0 8.0]
    @test_throws Exception Tenferro.RustCall.result_to_exception(
        Tenferro._rust_call(ctx.graph, Tenferro.RustCrate.copy_array, UInt(10^6), zeros(UInt8, 8), Int32(1)))
    close(ctx)
end
