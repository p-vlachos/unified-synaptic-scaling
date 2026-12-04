# --- Parameter structs ---
@with_kw struct NeuronalParameters
    vleak_e::Float64 = -60.         # Resting potential for E neurons (mv)
    vleak_i::Float64 = -60.         # Resting potential for I neurons (mV)
    tau_m::Float64 = 20.            # Membrane time constant (ms)
    vreset_e::Float64 = -60.        # Voltage reset for E neurons (mV)
    vreset_i::Float64 = -60.        # Voltage reset for I neurons (mV)
    vth0_e::Float64 = -50.          # Voltage threshold for E neurons (mV)
    vth0_i::Float64 = -50.          # Voltage threshold for I neurons (mV)
    tau_refrac::Float64 = 2.        # Absolute refractory period (ms)
end

@with_kw struct SynapticParameters
    rev_e::Float64 = 0.             # Reversal potential for E synapses (mV)
    rev_i::Float64 = -80.           # Reversal potential for I synapses (mV)
    tau_e::Float64 = 2.             # Time-constant for E synapses (ms)
    tau_i::Float64 = 5.             # Time-constant for I synapses (ms)
    weight_e_min::Float64 = .01     # Minimum E➡E synaptic weight (percentage of initial weight)
end

@with_kw struct PlasticityParameters
    # ___ eSTDP ___ (Parameter values from Bi & Poo (2001))
    A_ltp::Float64 = .0096          # Amplitude of potentiation
    A_ltd::Float64 = .0053          # Amplitude of depression
    tau_ltp::Float64 = 16.8         # Time window for LTP (ms)
    tau_ltd::Float64 = 33.7         # Time window for LTD (ms)
end

##################################################
# ______ --- Spiking neuron simulation --- _____ #
##################################################
@with_kw struct SimulationParameters
    dt::Float64 = .1                # Simulation timestep (ms)
    plasticity::Bool = true         # Allow E➡E plasticity
    normalization::Bool = true      # Include synaptic normalization
    scaling::Bool = true            # Include synaptic scaling
    n_spikes_rec::Int64 = 1e8       # Maximum number of spikes to keep track
end

@with_kw struct TrackerOptions
    track_weights::Bool = true      # Track synaptic weights
    track_scaleTrace::Bool = true   # Trace trace for synaptic scaling
end

@with_kw struct KestenParameters
    μ_ϵ::Float64 = .99              # Mean for sampling ϵ
    std_ϵ::Float64 = .05            # Standard dev. for sampling ϵ
    std_η::Float64 = .03            # Standard dev. for sampling η
    kes_dt::Float64 = 1.            # Timestep of Kesten process (applied every kes_dt; ms)
end

# Don't touch (works for uniform firing rates)!
@with_kw struct InputParameters
    Ne::Int64 = 10_000              # Number of E input neurons
    Ni::Int64 = round(Int, Ne/4)    # Number of I input neurons
    erex::Float64 = .003            # Mean rate of external E inputs (kHz; Hromadka, 2008)
    irex::Float64 = .005            # Mean rate of external I inputs (kHz)
    σ2rx::Float64 = 1.04            # Variance of the log of firing rate (E & I)
    j_e::Float64 = .0065            # Initial mean E input strength (pF)
    j_i::Float64 = j_e *.9          # Initial mean I input strength (pF)
end

@with_kw struct ScalingParameters
    tau_norm::Float64 = 1.          # Normalization timescale (ms)
    dt_norm::Float64 = 10.          # Time-interval for synaptic normalization (ms)
    compartments::Int64 = 1         # Number of dendritic compartments
    tar_scale::Float64 = .003       # Target rate for synaptic scaling (kHz) [Tur: 4.0e-4, Ibata: .001, sims: .003]
    tau_effector::Float64 = 3.6e6   # Effector time constant (τₑ; ms) [7.2e6, 3.6e6, 1.8e6]
    tau_sensor::Float64 = 9.e5      # Activity sensor time-constant (τₐ; ms) [22.5e4, 9.e5, 3.6e6]
    wtar_max_sc::Float64 = 100.     # Multiply this with the initial weights target to get the max target [Local: 1.42, Bath: 1.58, Turr: 2.4]
end

@with_kw struct TrackerSingle
    T::Int64
    Ncells::Int64
    Nsteps::Int64 = 1_000                       # How many timepoints to record
    tracker_dt::Float64 = round(T/Nsteps)       # How often to record in trackers (ms)
    weights_tr::Matrix{Float64} = zeros(Ncells, Nsteps)
    scale_trace_tr::Vector{Float64} = zeros(Nsteps)
end
