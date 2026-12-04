using Distributions
using Statistics
using EasyFit

Θ(x::Float64) = x > 0. ? 1. : 0.  # Heaviside step function

function alpha_fun(t; t0::Float64, tau::Float64)
    (abs(t - t0) / tau > 10) && (return 0.) # If Δt > 10*tau ➡ set to 0. to avoid computations
    return  exp(1 - (t - t0) / tau) * Θ(1. * (t - t0)) * (t - t0) / tau
end

function exp_fun(t; t0::Float64, tau::Float64)
    (abs(t - t0) / tau > 10) && (return 0.)
    return exp((t0 - t) / tau) * Θ(1. * (t - t0))
end

function gaus_fun(t; t0::Float64, sigma::Float64)
    (abs(t - t0) / sigma > 10) && (return 0.)
    return (1 / (sigma * sqrt(2*pi))) * exp(-0.5 * ((t - t0) / sigma)^2)
end

function convolveSpikes(spikeTimes::Vector{Float64}; interval::AbstractVector, tau::Float64=100., kernel::String="gaussian")
    @assert (kernel in ["exponential", "alpha", "gaussian"]) "Available kernels: 'exponential', 'alpha'."
    rates::Vector{Float64} = zeros(length(interval))
    x::Vector{Float64} = zeros(size(rates))
    for (ind, t0) in enumerate(filter(i->(i>0), spikeTimes))
        if kernel == "alpha"
            x = alpha_fun.(interval, t0=t0, tau=tau)
        elseif kernel == "exponential"
            x = exp_fun.(interval, t0=t0, tau=tau)
        else
            x = gaus_fun.(interval, t0=t0, sigma=tau)
        end
        x[isnan.(x)] .= 0.
        rates[:] .+= x
    end
    if kernel == "gaussian"
        @. rates *= 1000 
    else
        @. rates /= tau / 1000
    end
    return rates
end

function convolveSpikes(spikeTimes::Matrix{Float64}; interval::AbstractVector, tau::Float64=100., kernel::String="gaussian")
    @assert (kernel in ["exponential", "alpha", "gaussian"]) "Available kernels: 'exponential', 'alpha'."
    Ncells::Int64 = size(spikeTimes)[2]
    rates::Matrix{Float64} = zeros(Ncells, length(interval))
    x::Vector{Float64} = zeros(length(interval))
    for cc = 1:Ncells
        for t0 in filter(i->(i>0), spikeTimes[:, cc])
            if kernel == "alpha"
                x = alpha_fun.(interval, t0=t0, tau=tau)
            elseif kernel == "exponential"
                x = exp_fun.(interval, t0=t0, tau=tau)
            else
                x = gaus_fun.(interval, t0=t0, sigma=tau)
            end
            x[isnan.(x)] .= 0.
            rates[cc, :] .+= x
        end
    end
    if kernel == "gaussian"
        @. rates *= 1000 
    else
        @. rates /= tau / 1000
    end 
    return rates
end

function binRates(spikeTimes::Vector{Float64}, interval::AbstractVector; window::Int64=20, binsize::Int64=10)
    t_start::Float64 = interval[1]
    t_end::Float64 = interval[end]
    bins::AbstractVector = t_start:binsize:t_end  # Define bins based on the interval
    Nbins::Int64 = length(bins) - 1
    rates::Vector{Float64} = zeros(Nbins)
    indx::Int64 = 0.    # Auxiliary variable
    t_last::Float64 = bins[end]   # Last spike time
    # Compute spike count per bin
    for ss in filter(i->(t_start<i<t_last), spikeTimes)
        indx = floor(Int, (ss-t_start)/binsize) + 1  # Find the bin index
        rates[indx] += 1
    end
    rates *= 1000 / binsize     # Convert to Hz
    # Smooth the rates
    smoothed_rates::Vector{Float64} = zeros(size(rates))
    smoothed_rates = movavg(rates, window).x
    return rates #smoothed_rates
end

function binRates(spikeTimes::Matrix{Float64}, interval::AbstractVector; window::Int64=20, binsize::Int64=10)
    t_start::Float64 = interval[1]
    t_end::Float64 = interval[end]
    bins::AbstractVector = t_start:binsize:t_end  # Define bins based on the interval
    Nbins::Int64 = length(bins) #- 1
    Ncells::Int64 = size(spikeTimes, 2)
    rates::Matrix{Float64} = zeros(Nbins, Ncells)
    indx::Int64 = 0.    # Auxiliary variable
    # Compute spike count per bin
    for cc in 1:Ncells
        for ss in filter(i->(t_start<i<t_end), spikeTimes[:, cc])
            indx = floor(Int, (ss-t_start)/binsize) + 1  # Find the bin index
            rates[indx, cc] += 1
        end
    end
    rates *= 1000 / binsize     # Convert to Hz
    # Smooth the rates
    smoothed_rates::Matrix{Float64} = zeros(size(rates))
    for cc in 1:Ncells
        smoothed_rates[:, cc] = movavg(rates[:, cc], window).x
    end
    return smoothed_rates
end

function KL_divergence(p::Vector{Float64}, q::Vector{Float64}, ϵ::Float64=1e-12)
    p_smooth = p .+ ϵ
    q_smooth = q .+ ϵ
    kl_div = sum(p_smooth .* log.(p_smooth ./ q_smooth))
    return kl_div
end

function compute_KL(p_vals::Vector{Float64}; Ex::Float64=0.0112, Ex2::Float64= 2.34e-4)
    mu_p::Float64 = mean(p_vals)
    # Scale experimental moments
    sc_factor::Float64 = mu_p / Ex
    mu_q::Float64 = Ex2 * sc_factor
    ex2_q::Float64 = Ex2 * sc_factor^2
    # Compute mean and variance for q sampling
    var_q::Float64 = log(ex2_q) - 2 * log(mu_q)
    mu_q_log::Float64 = log(mu_q) - var_q / 2
    # Sample q distribution
    q_vals::Vector{Float64} = rand(LogNormal(mu_q_log, sqrt(var_q)), length(p_vals))
    # Compute KL divergence
    kl_div = KL_divergence(p_vals, q_vals)
    return kl_div
    # return mean(abs.(sort(p_vals)) .- sort(q_vals)) # Wasserstein distance
end

function top_mass_fraction(data::Vector{Float64}; fraction::Float64=0.01)
    data_sorted::Vector{Float64} = sort(data, rev=true)
    threshold_index::Int64 = ceil(Int, length(data) * fraction)
    top_mass::Float64 = sum(data_sorted[1:threshold_index]) / sum(data_sorted)
    return top_mass, (threshold_index/length(data))
end

function compareECDFs(data::Vector{Float64}; μ::Float64=1.8, σ2_log10::Float64=0.0877, tail_quantile::Float64=.95)
    # Compute the Wasserstein 1 and 2 distances
    # between data and an experimentally observed distribution (from Loewenstein)
    # Scale the distributions to have equal means
    σ2::Float64 = σ2_log10 * log(10)^2
    data = data ./ mean(data)
    # Unit-mean log-normal: E[X] = exp(μ + σ²/2) = 1  ⟹  μ = -σ²/2
    q_vals::Vector{Float64} = rand(LogNormal(-σ2/2, sqrt(σ2)), length(data))
    
    # Sort samples
    data = sort(data)
    q_vals = sort(q_vals)
    N::Int64 = length(data)
    M::Int64 = length(q_vals)
    
    # Quantile grid
    q_grid = range(0, 1, length=max(N, M))

    # Empirical quantile functions
    Fdata = quantile(data, q_grid)
    Fq = quantile(q_vals, q_grid)
    
    return mean(abs.(Fdata .- Fq)),  sqrt(mean((Fdata .- Fq).^2))
end