module TenferroSpecialFunctionsExt

using SpecialFunctions: erf, erfc
using Tenferro: EagerTensor, TracedTensor, RustCrate, _rust_call
using RustCall

for (f, code) in ((:erf, 12), (:erfc, 13))
    @eval begin
        function Base.Broadcast.broadcasted(::typeof($f), a::EagerTensor{T,N}) where {T<:Union{Float32,Float64},N}
            id = RustCall.result_to_exception(_rust_call(a.graph, RustCrate.unary, UInt(a.id), Int32($code)))
            return EagerTensor{T,N,typeof(a.graph)}(a.graph, id, a.dims)
        end
        function Base.Broadcast.broadcasted(::typeof($f), a::TracedTensor{T,N}) where {T<:Union{Float32,Float64},N}
            id = RustCall.result_to_exception(_rust_call(a.graph, RustCrate.traced_unary, UInt(a.id), Int32($code)))
            return TracedTensor{T,N,typeof(a.graph)}(a.graph, id, a.dims)
        end
    end
end

end
