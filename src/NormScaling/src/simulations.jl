function simSingleNeuron(paramDict::Dict; weights_old=nothing, rex_old=nothing)

    @unpack dt, n_spikes_rec, plasticity, normalization, scaling = SimulationParameters()
    @unpack track_weights, track_scaleTrace = TrackerOptions()
    @unpack vleak_e, vreset_e, vth0_e, tau_m, tau_refrac = NeuronalParameters()
    @unpack rev_e, rev_i, tau_e, tau_i, weight_e_min = SynapticParameters()
    @unpack Ne, Ni, erex, irex, σ2rx, j_e, j_i = InputParameters()
    @unpack compartments = ScalingParameters()

    @unpack T, random_seed, input_mode = paramDict

    @assert (input_mode in ["control", "block", "lesion", "stimulation"]) string("Input mode ", input_mode, " not implemented")

    (plasticity) && (@unpack A_ltp, A_ltd, tau_ltp, tau_ltd = PlasticityParameters())

    scale_flag_stim::Bool = false
    if !scaling && (input_mode == "stimulation")
        scaling = true
        scale_flag_stim = true
    end

    # Normalization
    if normalization
        @unpack tau_norm, dt_norm = ScalingParameters()
        dt_norm = round(Int, dt_norm/dt)
    end

    # Synaptic Scaling
    if scaling || track_scaleTrace
        @unpack tar_scale, tau_sensor = ScalingParameters()
        (scaling) && (@unpack wtar_max_sc = ScalingParameters())
        tau_effector = ((2.23) / ((tau_sensor / 3_600_000.) + 0.96)) * 3_600_000.
    end

    # Initialization
    @info "Initializing"
    (random_seed != 0) && (Random.seed!(random_seed))       # Set the random seed
    Nsteps::Int64 = round(Int, T/dt)                        # Total simulation timesteps
    Ncells::Int64 = Ne + Ni                                 # Total number of cells
    v::Float64 = vreset_e + (vth0_e - vreset_e) * rand()    # Membrane voltage (mV)
    times::Vector{Float64} = zeros(n_spikes_rec)            # Times of neuronal spikes
    n_spikes::Int64 = 0                                     # Count of neuronal spikes
    lastSpike::Float64 = -100.                              # Time of last spike
    forwardInputsE::Float64 = 0.                            # Summed E weights of input spikes
    forwardInputsI::Float64 = 0.                            # Summed I weights of input spikes
    ge::Float64 = 0.                                        # Excitatory input conductances
    gi::Float64 = 0.                                        # Inhibitory input conductances

    # Auxiliary variables
    t::Float64 = 0.
    temp::Float64 = 0.
    temp_int::Int64 = 0
    plast_flag::Bool = false
    block_flag::Bool = false
    trackers_on::Bool = false

    # Initialize weights
    weights::Vector{Float64} = zeros(Ncells)
    if isnothing(weights_old)
        # Uniform distribution of weights
        @. weights[1:Ne] = j_e
        @. weights[Ne+1:Ncells] = j_i
    else
        @. weights = weights_old
    end

    # Calculate normalization parameters
    n_first::Int64 = 2                                  # Synapses in the smallest compartment
    skew::Float64 = 2.                                  # Growth exponent of the compartment sizes
    n_layers::Int64 = 3                                 # OML, IML, DG
    layer_bounds::Matrix{Int64} = zeros(2, n_layers)    # First/last synapse index of each layer
    if normalization || plasticity
        bounds::Matrix{Int64} = zeros(2, compartments)
        comp_off::Int64 = 0                             # Compartments assigned so far
        syn_off::Int64 = 0                              # Synapses assigned so far
        for lay in 1:n_layers
            layer_bounds[1, lay] = syn_off + 1
            layer_bounds[2, lay] = (lay == n_layers) ? Ne : syn_off + Ne ÷ n_layers
            syn_off = layer_bounds[2, lay]
        end
        if compartments >= n_layers
            # One ramp per layer, so the three layers have matched size distributions
            for lay in 1:n_layers
                nc_l = (lay == n_layers) ? (compartments - comp_off) : (compartments ÷ n_layers)
                off = layer_bounds[1, lay] - 1
                ne_l = layer_bounds[2, lay] - off
                rem_syn = ne_l - n_first * nc_l
                @assert rem_syn >= 0 "Ne too small for $(nc_l) compartments of $(n_first) in layer $(lay)"
                for cl in 1:nc_l
                    bounds[1, comp_off + cl] = off + n_first * (cl - 1) + round(Int, rem_syn * ((cl - 1) / nc_l)^skew) + 1
                    bounds[2, comp_off + cl] = off + n_first * cl + round(Int, rem_syn * (cl / nc_l)^skew)
                end
                comp_off += nc_l
            end
        else
            # Too few compartments to split by layer: one ramp over all synapses
            rem_syn = Ne - n_first * compartments
            @assert rem_syn >= 0 "Ne too small for $(compartments) compartments of $(n_first)"
            for comp in 1:compartments
                bounds[1, comp] = n_first * (comp - 1) + round(Int, rem_syn * ((comp - 1) / compartments)^skew) + 1
                bounds[2, comp] = n_first * comp + round(Int, rem_syn * (comp / compartments)^skew)
            end
        end
        @assert bounds[1, 1] == 1 && bounds[2, compartments] == Ne "compartments do not cover all synapses"
    end
    if normalization
        weights_sum::Float64 = 0.
        weights_target::Float64 = 0.
        weights_target_comp::Vector{Float64} = zeros(compartments)
        alpha_sc::Vector{Float64} = zeros(compartments)
        for comp in 1:compartments
            for cc in bounds[1, comp]:bounds[2, comp]
                weights_target_comp[comp] += weights[cc]
            end
        end
        weights_target = sum(weights_target_comp)
        for comp in 1:compartments
            alpha_sc[comp] = weights_target_comp[comp] / weights_target
        end
    end

    if scaling || track_scaleTrace
        if scaling && normalization
            w_tar_max::Float64 = weights_target * wtar_max_sc
        end
        tar_scale = copy(tar_scale) * tau_sensor
        trace_scale::Float64 = tar_scale        # Trace for synaptic scaling
    end

    # Plasticity variables
    if plasticity
        spiked::Bool = false                    # Track spiking
        traceSpike::Float64 = 0.                # Trace of spiking activity
        trace_in::Vector{Float64} = zeros(Ne)   # Traces of E input spikes
    end

    # Initialize firing rates
    expdist = Exponential()
    rex::Vector{Float64} = zeros(Ncells)
    if isnothing(rex_old)
        # Lognormal distribution of firing rates
        for cc = 1:Ne
            rex[cc] = rand(LogNormal(log(erex) - (σ2rx/2), sqrt(σ2rx)))
        end
        for cc = Ne+1:Ncells
            rex[cc] = rand(LogNormal(log(irex) - (σ2rx/2), sqrt(σ2rx)))
        end
    else
        @. rex = rex_old / 1000.    # To kHz
    end
    nextx::Vector{Float64} = rand(expdist, Ncells) ./ rex

    t_plasticity::Int64 = round(Int, Nsteps * .1)
    t_block::Int64 = round(Int, Nsteps * .25)
    t_lesion::Int64 = round(Int, Nsteps * .4)
    t_stim_start::Int64 = round(Int, Nsteps * .5)
    t_stim_end::Int64 = round(Int, Nsteps * .75)

    is_lesioned::Vector{Bool} = falses(Ne)              # Fast membership test
    prune_idx::Vector{Int64} = zeros(Int, Ne)           # Position of each synapse within list_pruned
    lesion_flag::Bool = false
    if input_mode == "lesion"
        n_lesion::Int64 = round(Int, (layer_bounds[2, 1] - layer_bounds[1, 1] + 1) / 3)   # One third of OML inputs
        list_pruned::Vector{Int64} = shuffle(layer_bounds[1, 1]:layer_bounds[2, 1])[1:n_lesion]
        pruned::Vector{Bool} = falses(n_lesion)
        is_lesioned[list_pruned] .= true
        for (k, cc) in enumerate(list_pruned)
            prune_idx[cc] = k
        end
        prune_dt::Int64 = max(1, floor(Int, (Nsteps - t_lesion) / n_lesion))   # Spread pruning over the remaining time
        pr_index::Int64 = 0
    end

    # --- Trackers ---
    if track_weights || track_scaleTrace
        (track_weights || track_scaleTrace) && (trackers_on = true)
        tracker_indx::Int64 = 0
        tracker = TrackerSingle(T=T, Ncells=Ncells)
        @unpack tracker_dt = tracker
        if tracker_dt < dt
            @info "WARNING: Allocating more memory than necessary ('tracker_dt' < 'dt')"
            tracker_dt = dt
        else
            tracker_dt = round(Int, tracker_dt/dt)
        end
        (track_weights) ? (@unpack weights_tr = tracker) : (weights_tr = nothing)
        (track_scaleTrace) ? (@unpack scale_trace_tr = tracker) : (scale_trace_tr = nothing)
    end

    if plasticity & (input_mode in ["control", "lesion"])
        plasticity = false
        plast_flag = true
    end

    # Main simulation loop
    @info "Running simulation with normalization=$(normalization), scaling=$(scaling), compartments=$(compartments)"
    @inbounds for tt in 1:Nsteps
        t = tt * dt

        # --- Manipulations ---
        if plast_flag && tt == t_plasticity
            # Allow weights to stabilize before switching plasticity on
            @info "Plasticity activated."
            plasticity = true
            plast_flag = false
        end

        # Activity blockade
        if input_mode == "block" && (tt == t_block)
            @info "TTX induced!"
            block_flag = true
            normalization = true
            scaling = true
            tar_scale = trace_scale
            # Calculate normalization parameters
            if normalization
                weights_target_comp .= 0.
                for comp in 1:compartments
                    for cc in bounds[1, comp]:bounds[2, comp]
                        weights_target_comp[comp] += weights[cc]
                    end
                end
                weights_target = sum(weights_target_comp)
                for comp in 1:compartments
                    alpha_sc[comp] = weights_target_comp[comp] / weights_target
                end
            end
        end

        # External stimulation
        if input_mode ==  "stimulation"
            if tt == t_stim_start
                @info "Stimulation activated."
                rex[1:round(Int, Ne*.25)] ./= 5.
                if scale_flag_stim
                    @info "De-activating scaling after reaching steady-state"
                    scaling = false
                end
            elseif tt == t_stim_end
                @info "Stimulation de-activated."
                rex[1:round(Int, Ne*.25)] .*= 5.
                plasticity = false
            end
        end

        if input_mode == "lesion" && tt == t_lesion
            lesion_flag = true
            rex[list_pruned] .= 0.
        end

        if input_mode == "lesion" && lesion_flag && (mod(tt - t_lesion, prune_dt) == 0) && (pr_index < n_lesion)
            pr_index += 1
            pruned[pr_index] = true
            weights[list_pruned[pr_index]] = 0.         # Kill synapse
        end

        # Scaling
        if scaling || track_scaleTrace
            trace_scale -= dt * trace_scale / tau_sensor
            if scaling
                if normalization
                    weights_target = max(weights_target + dt * (1. - (weights_target / w_tar_max)) * (1. - trace_scale / tar_scale) / tau_effector, 1e-5)
                    @simd for comp = 1:compartments
                        weights_target_comp[comp] = alpha_sc[comp] * weights_target
                    end
                else
                    @simd for cc in 1:Ne
                        weights[cc] += dt * weights[cc] * (1 - trace_scale/tar_scale) / tau_effector
                    end
                end
            end
        end

        # Normalization
        if normalization && (mod(tt, dt_norm) == 0)
            for comp = 1:compartments
                weights_sum = 0.
                @simd for cc in bounds[1, comp]:bounds[2, comp]
                    weights_sum += weights[cc]
                end
                temp = ((weights_target_comp[comp] / weights_sum) - 1.) / tau_norm
                @simd for cc in bounds[1, comp]:bounds[2, comp]
                    if input_mode == "lesion" && cc in list_pruned
                        if !(is_lesioned[cc] && pruned[prune_idx[cc]])
                            weights[cc] = max(weights[cc] + (weights[cc] * temp), 1e-8)
                        end
                    else
                        weights[cc] = max(weights[cc] + weights[cc] * temp, 1e-8)
                    end
                end
            end
        end

        # Trace decay
        if plasticity
            traceSpike -= dt * traceSpike / tau_ltd
            @. trace_in -= dt * trace_in / tau_ltp
        end

        # Calculate external input
        for cc in 1:Ncells
            while t > nextx[cc]
                nextx[cc] += rand(expdist) / rex[cc]
                if cc <= Ne
                    forwardInputsE += weights[cc]
                    if plasticity
                        # LTD component
                        trace_in[cc] += 1.
                        if input_mode == "lesion" && cc in list_pruned
                            if !(is_lesioned[cc] && pruned[prune_idx[cc]])
                                weights[cc] = max(weights[cc] - (A_ltd * traceSpike) * weights[cc], 1e-8)
                            end
                        else
                            weights[cc] = max(weights[cc] - (A_ltd * traceSpike) * weights[cc], 1e-8)
                        end
                    end
                else
                    forwardInputsI += weights[cc]
                end
            end
        end

        if (t > lastSpike+tau_refrac) && !block_flag

            ge += -dt * ge / tau_e + forwardInputsE
            gi += -dt * gi / tau_i + forwardInputsI

            v += dt * ((vleak_e - v) + ge * (rev_e - v) + gi * (rev_i - v)) / tau_m

            if (v > vth0_e) # Spike

                n_spikes += 1
                if n_spikes <= n_spikes_rec
                    # Record spike
                    times[n_spikes] = t
                end

                lastSpike = t
                v = vreset_e
                if plasticity
                    traceSpike += 1.
                    spiked = true
                end
                (scaling || track_scaleTrace) && (trace_scale += 1.)
            end
        end

        if plasticity
            if spiked
                # LTP component
                for comp in 1:compartments
                    @simd for cc in bounds[1, comp]:bounds[2, comp]
                        if input_mode == "lesion" && cc in list_pruned
                            if !(is_lesioned[cc] && pruned[prune_idx[cc]])
                                weights[cc] += A_ltp * trace_in[cc] * (weights_target_comp[comp] - weights[cc])
                            end
                        else
                            weights[cc] += A_ltp * trace_in[cc] * (weights_target_comp[comp] - weights[cc])
                        end
                    end
                end
            end
        end

        # --- Trackers ---
        if trackers_on && mod(tt-1, tracker_dt) == 0
            tracker_indx += 1
            (track_weights) && (@. weights_tr[:, tracker_indx] = weights)
            (track_scaleTrace) && (scale_trace_tr[tracker_indx] = trace_scale)
        end

        # Reset parameters
        forwardInputsE = 0.
        forwardInputsI = 0.
        (plasticity) && (spiked = false)
    end

    # _____ --- Prepare outputs --- _____
    @info "simulation completed. Saving results..."
    (count(i->i == 0., times) > 0) && (times = times[1:findfirst(i->i==0., times)-1])  # Trim unused entries
    (track_scaleTrace) && (@. scale_trace_tr /= tau_sensor / 1000)
    rex .*= 1000. # To Hz

    return (times, n_spikes, weights, rex), (weights_tr, scale_trace_tr)
end
