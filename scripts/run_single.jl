using DrWatson
@quickactivate "unified-synaptic-scaling"

using GLMakie
include(srcdir("runsim.jl"))
include(srcdir("utilities.jl"))

T = 1_000_000.
input_mode = "control"      # ["control", "block", "lesion", "stimulation"]
random_seed = 2001
load_previous = false

# Create dictionaries of simulation parameters
dicts = @strdict T input_mode random_seed load_previous
paramDict = dict_list(dicts)

descr = "control"

# Run simulation
runSim(paramDict, description=descr)

###########################################################################
### Load data and make some plots
###########################################################################
date_folder = string(Date(now()), "/", descr);
data_folder = datadir("sims", date_folder);
plot_folder = plotsdir(date_folder);
sim_names = readdir(data_folder)
data = wload(datadir(data_folder, sim_names[1]));

# Some examples
weights = data["results/weights"];
trace = data["trackers/trace_scale"];

fig = Figure()
ax = Axis(fig[1, 1], xlabel=L"\text{timesteps}", ylabel=L"\text{activity (Hz)}")
lines!(ax, trace, color=:blue, linewidth=2)

fig = Figure()
ax = Axis(fig[1, 1], xlabel=L"\text{synaptic size}", ylabel=L"\text{frequency}")
hist!(ax, weights[1:1000, end], bins=200)
