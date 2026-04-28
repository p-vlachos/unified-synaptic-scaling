using DrWatson
@quickactivate "unified-synaptic-scaling"

using Statistics
using CSV
using HDF5
using Dates

####################################################################
# _____________________ --- Ibata (bath) --- _______________________
####################################################################

function param_fitting(tss, tys, conditions, low_vals, high_vals, mid_vals, T, dt, y_init)
    # Some parameters
    T = T / dt
    x_init = 1.
    y_T = y_init
    x_m = maximum(high_vals)

    conditions ./= dt
    results = zeros(length(tss), length(tys))
    
    Threads.@threads for tsi in eachindex(tss)
        ts = tss[tsi]
        x = x_init
        y = y_init
        store_x = zeros(length(mid_vals))
        @info "Running ts: $(tsi)/$(length(tss)), value: $(ts/360_000)"
        for (tyi, ty) in enumerate(tys)
            indx = 1
            flag = true
            for tt in 1:T
                x += dt * (1. - x/x_m) * (1. - y/y_T) / ts
                y -= dt * y/ty
                # Conditions
                if tt == conditions[indx]
                    if !(low_vals[indx] < x < high_vals[indx])
                        flag = false
                        break
                    end
                    store_x[indx] = x
                    indx += 1
                end
            end
            store_x ./= store_x[1]
            if flag
                results[tsi, tyi] = sum(abs.(store_x .- mid_vals))
            end
            # Reset params
            x = x_init
            y = y_init
        end
    end
    return results
end

data_exp = [13.072407045,
            13.9726027397,
            16.7514677104,
            17.6125244618,
            19.843444227,
            21.1350293542]
#
high_vals = data_exp[2:2:6] ./ data_exp[1]
mid_vals = data_exp[1:2:6] ./ data_exp[1]
low_vals = mid_vals .- (high_vals .- mid_vals)

# The one bellow is saved
tss = collect(1:.25:361) .* 60_000   # ms (vert)    # This is 6 hours 1-min intervals
tys = collect(1:1:1441) .* 60_000   # ms (horiz)   # This is 24 days 3-min intervals

T = 84_400_000
dt = 1.
y_init = .001
conditions = [1, 14_400_000, 84_400_000]

results = param_fitting(tss, tys, conditions, low_vals, high_vals, mid_vals, T, dt, y_init)

save_name = "fitted_params_Ibata_bath_highres"
folder_name = "Ibata"
save_folder = datadir("param_fit", folder_name)
(!isdir(save_folder)) && (mkpath(save_folder))
fid = h5open(joinpath(save_folder, save_name), "w")
fit_data = create_group(fid, "results")
fit_data["result"] = results
fit_data["tau_e"] = tss
fit_data["tau_a"] = tys
close(fid)

@info "Parameter fitting complete. Results saved to $(joinpath(save_folder, save_name))"