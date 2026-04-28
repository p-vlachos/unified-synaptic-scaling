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

    # Normalization
    if normalization
        @unpack tau_norm, dt_norm = ScalingParameters()
        dt_norm = round(Int, dt_norm/dt)
    end

    # Synaptic Scaling
    if scaling || track_scaleTrace
        @unpack tar_scale, tau_sensor = ScalingParameters()
        (scaling) && (@unpack tau_effector, wtar_max_sc = ScalingParameters())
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
    if normalization
        weights_sum::Float64 = 0.
        weights_target::Float64 = 0.
        bounds::Matrix{Int64} = zeros(2, compartments)
        (input_mode == "lesion") && (N_mem::Int64 = round(Int, Ne / compartments))  # Used for the "lesion" case
        weights_target_comp::Vector{Float64} = zeros(compartments)
        alpha_sc::Vector{Float64} = zeros(compartments)
        temp_int = floor(Int, Ne / compartments)
        for comp in 1:compartments
            bounds[1, comp] = (temp_int*(comp - 1)) + 1
            (comp == compartments) ? (bounds[2, comp] = Ne) : (bounds[2, comp] = temp_int * comp)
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
        if scaling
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

    lesion_flag::Bool = false
    if input_mode == "lesion"
        comps_per_layer::Int64 = (compartments > 2) ? round(Int, compartments / 3) : 1   # Assume equal number of compartments per layer
        lession_num::Int64 = floor(Int, N_mem/3)                # One third of inputs will be lesioned
        prune_dt::Int64 = 500_000                               # Time interval for pruning (ms)
        prune_dt = round(Int, prune_dt/dt)
        pruned::Vector{Bool} = falses(lession_num*comps_per_layer)
        list_pruned::Vector{Int64} = zeros(round(Int, lession_num*comps_per_layer)) # List of indices to be pruned (first lession_num inputs from each compartment)
        temp_int = 1
        for comp = 1:comps_per_layer
            for cc in 1:lession_num
                list_pruned[temp_int] = (comp-1)*N_mem + cc
                temp_int += 1
            end
        end
        shuffle!(list_pruned)   # Randomize pruning order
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

    t_plasticity::Int64 = round(Int, Nsteps * .1)
    # t_stim_start::Int64 = round(Int, Nsteps * .5)
    # t_stim_end::Int64 = round(Int, Nsteps * .55)
    # t_lesion::Int64 = round(Int, Nsteps * .5)
    # t_block::Int64 = round(Int, Nsteps * .25)

    # Main simulation loop
    @info "Running simulation with normalization=$(normalization), scaling=$(scaling), compartments=$(compartments)"
    @inbounds for tt in 1:Nsteps
        t = tt * dt

        # --- Manipulations --- uncomment the ones you want to apply
        if plast_flag && tt == t_plasticity
            # Allow weights to stabilize before switching plasticity on
            @info "Plasticity activated."
            plasticity = true
            plast_flag = false
        end

        # # Activity blockade
        # if input_mode == "block" && (tt == t_block)
        #     @info "TTX induced!"
        #     block_flag = true
        # end

        # if tt == t_block
        #     normalization = true
        #     scaling = true
        #     tar_scale = trace_scale 
        #     # Calculate normalization parameters
        #     if normalization
        #         temp = floor(Int, Ne / compartments)
        #         for comp in 1:compartments
        #             bounds[1, comp] = (temp*(comp - 1)) + 1
        #             (comp == compartments) ? (bounds[2, comp] = Ne) : (bounds[2, comp] = temp * comp)
        #             for cc in bounds[1, comp]:bounds[2, comp]
        #                 weights_target_comp[comp] += weights[cc]
        #             end
        #         end
        #         weights_target = sum(weights_target_comp)
        #         for comp in 1:compartments
        #             alpha_sc[comp] = weights_target_comp[comp] / weights_target
        #         end
        #     end
        # end

        # # External stimulation
        # if input_mode ==  "stimulation"
        #     if tt == t_stim_start
        #         @info "Stimulation activated."
        #         rex[1:round(Int, Ne*.25)] .*= 10.
        #     elseif tt == t_stim_end
        #         @info "Stimulation de-activated."
        #         rex[1:round(Int, Ne*.25)] ./= 10.
        #     end
        # end

        # if input_mode == "lesion" && tt == t_lesion
        #     lesion_flag = true
        #     rex[list_pruned] .= 0.
        # end

        # if lesion_flag && (mod(tt, prune_dt) == 0)
        #     pr_index += 1
        #     (pr_index == lession_num*comps_per_layer) && (lesion_flag=false)    # No more synapses to prune
        #     pruned[pr_index] = true
        #     weights[list_pruned[pr_index]] = 0. # Kill synapse
        # end

        # Scaling
        if scaling || track_scaleTrace
            trace_scale -= dt * trace_scale / tau_sensor
            if scaling
                if normalization
                    weights_target += dt * (1. - (weights_target / w_tar_max)) * (1. - trace_scale / tar_scale) / tau_effector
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
                        if !pruned[findfirst(i->i==cc, list_pruned)]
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
                            if !pruned[findfirst(i->i==cc, list_pruned)]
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
                            if !pruned[findfirst(i->i==cc, list_pruned)]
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
