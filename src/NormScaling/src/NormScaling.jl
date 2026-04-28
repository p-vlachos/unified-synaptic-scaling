module NormScaling
    using Random
    using UnPack
    using StatsBase
    using Parameters
    using ProgressBars
    using LinearAlgebra
    using Distributions
    
    include("structs.jl")
    include("simulations.jl")

    export simSingleNeuron
    export compute_KL, top_mass_fraction, compareECDFs
end # module NormScaling
