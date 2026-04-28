using DrWatson
@quickactivate "unified-synaptic-scaling"

using Statistics
using CSV
using HDF5
using Dates

####################################################################
# _____________________ --- Ibata (soma) --- _______________________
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


data_exp_2A = [1.04817518248,
            1.0,
            0.956204379562,
            1.23357664234,
            1.17664233577,
            1.1197080292,
            1.29635036496,
            1.23211678832,
            1.16788321168,
            1.34598540146,
            1.27737226277,
            1.20875912409,
            1.4204379562,
            1.34744525547,
            1.27445255474]
#
high_vals_2A = data_exp_2A[1:3:15]
mid_vals_2A = data_exp_2A[2:3:15]
low_vals_2A = data_exp_2A[3:3:15]

data_exp_3B = [1.04307692308,
            1.0,
            0.963076923077,
            1.13230769231,
            1.08923076923,
            1.04615384615,
            1.20923076923,
            1.16307692308,
            1.12,
            1.31384615385,
            1.26769230769,
            1.21538461538,
            1.38153846154,
            1.32923076923,
            1.27076923077,
            1.40923076923,
            1.35384615385,
            1.29538461538]
#
high_vals_3B = data_exp_3B[1:3:18]
mid_vals_3B = data_exp_3B[2:3:18]
low_vals_3B = data_exp_3B[3:3:18]

data_exp_S1 = [1.07604562738,
            1.0,
            0.916349809886,
            1.22053231939,
            1.14144486692,
            1.0608365019,
            1.34372623574,
            1.26007604563,
            1.17338403042,
            1.36501901141,
            1.27680608365,
            1.18403041825,
            1.42281368821,
            1.33460076046,
            1.2433460076]
#
high_vals_S1 = data_exp_S1[1:3:15]
mid_vals_S1 = data_exp_S1[2:3:15]
low_vals_S1 = data_exp_S1[3:3:15]

# Timepoints: 0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5 hours
high_vals = [max(high_vals_2A[1], high_vals_3B[1]),     # 0 hr
            max(high_vals_3B[2], high_vals_S1[1]),      # 0.5 hr
            max(high_vals_2A[2], high_vals_S1[2]),      # 1 hr
            high_vals_3B[3],                            # 1.5 hr
            max(high_vals_2A[3], high_vals_S1[3]),      # 2 hr
            high_vals_3B[4],                            # 2.5 hr
            max(high_vals_2A[4], high_vals_S1[4]),      # 3 hr
            high_vals_3B[5],                            # 3.5 hr
            max(high_vals_2A[5], high_vals_S1[5]),      # 4 hr
            high_vals_3B[6]]                            # 4.5 hr
#
mid_vals = [mean([mid_vals_2A[1], mid_vals_3B[1]]),     # 0 hr
            mean([mid_vals_3B[2], mid_vals_S1[1]]),     # 0.5 hr
            mean([mid_vals_2A[2], mid_vals_S1[2]]),     # 1 hr
            mid_vals_3B[3],                             # 1.5 hr
            mean([mid_vals_2A[3], mid_vals_S1[3]]),     # 2 hr
            mid_vals_3B[4],                             # 2.5 hr
            mean([mid_vals_2A[4], mid_vals_S1[4]]),     # 3 hr
            mid_vals_3B[5],                             # 3.5 hr
            mean([mid_vals_2A[5], mid_vals_S1[5]]),     # 4 hr
            mid_vals_3B[6]]                             # 4.5 hr
#
low_vals = [min(low_vals_2A[1], low_vals_3B[1]),        # 0 hr
            min(low_vals_3B[2], low_vals_S1[1]),        # 0.5 hr
            min(low_vals_2A[2], low_vals_S1[2]),        # 1 hr
            low_vals_3B[3],                             # 1.5 hr
            min(low_vals_2A[3], low_vals_S1[3]),        # 2 hr
            low_vals_3B[4],                             # 2.5 hr
            min(low_vals_2A[4], low_vals_S1[4]),        # 3 hr
            low_vals_3B[5],                             # 3.5 hr
            min(low_vals_2A[5], low_vals_S1[5]),        # 4 hr
            low_vals_3B[6]]                             # 4.5 hr
#

# The one bellow is saved
tss = collect(1:.1:181) .* 60_000   # ms (vert)    # This is 3 hours .5-min intervals
tys = collect(1:.1:721) .* 60_000   # ms (horiz)   # This is 24 days 1-min intervals

T = 16_200_000
dt = 1.
y_init = .001
conditions = round.(Int, vcat([1], [0.5, 1, 1.5, 2., 2.5, 3., 3.5, 4., 4.5] .* 3_600_000))

results = param_fitting(tss, tys, conditions, low_vals, high_vals, mid_vals, T, dt, y_init)

save_name = "fitted_params_Ibata_soma_highres"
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