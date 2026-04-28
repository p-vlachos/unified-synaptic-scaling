# Use these function to run simulations
using NormScaling
using HDF5
using Dates

function runSim(paramDict::Vector{Dict{String, Any}}; saveResults::Bool=true, weights=nothing, rex=nothing, description::String="")
    
    for paramSet in paramDict
        if !isnothing(weights)
            sim_results, sim_trackers = simSingleNeuron(paramSet, weights_old=weights, rex_old=rex)
            save_name = string(savename(paramSet), "_extended.h5")
        else
            sim_results, sim_trackers = simSingleNeuron(paramSet)
            save_name = savename(paramSet,"h5")
        end

        # save results
        if saveResults
            folder_name = string(Date(now()), "/",description)
            save_folder = datadir("sims", folder_name)
            (!isdir(save_folder)) && (mkpath(save_folder))
            fid = h5open(joinpath(save_folder, save_name), "w")
            results = create_group(fid, "results")
            results["times"] = sim_results[1]
            results["ns"] = sim_results[2]
            results["weights"] = sim_results[3]
            results["rex"] = sim_results[4]
            trackers = create_group(fid, "trackers")
            (!isnothing(sim_trackers[1])) && (trackers["weights"] = sim_trackers[1])
            (!isnothing(sim_trackers[2])) && (trackers["trace_scale"] = sim_trackers[2])
            close(fid)
        end
    end
end
