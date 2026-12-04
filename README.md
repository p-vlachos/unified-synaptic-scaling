# unified-synaptic-scaling

Code for the article:

> Vlachos, [first name] and Triesch, J. *Local competition and global regulation of synaptic resources as a unified framework for synaptic scaling.* Communications Biology (2027).

- Archived code (this version): https://doi.org/10.5281/zenodo.[CODE DOI]
- Data and source data for all figures: https://doi.org/10.5281/zenodo.[DATA v2 DOI]

## Installation

This code base is using the [Julia Language](https://julialang.org/) and
[DrWatson](https://juliadynamics.github.io/DrWatson.jl/stable/)
to make a reproducible scientific project named
> unified-synaptic-scaling

To (locally) reproduce this project, do the following:

0. Download this code base. Notice that raw data are typically not included in the
   git-history and may need to be downloaded independently (see [Data](#data)).
1. Open a Julia console and do:
   ```
   julia> using Pkg
   julia> Pkg.add("DrWatson") # install globally, for using `quickactivate`
   julia> Pkg.activate("path/to/this/project")
   julia> Pkg.instantiate()
   ```

This will install all necessary packages for you to be able to run the scripts and
everything should work out of the box, including correctly finding local paths.

You may notice that most scripts start with the commands:
```julia
using DrWatson
@quickactivate "unified-synaptic-scaling"
```
which auto-activate the project and enable local path handling from DrWatson.

The exact versions of all packages are recorded in `Manifest.toml`.

## Data

The simulation results are too large for the git history. Download them from Zenodo
(https://doi.org/10.5281/zenodo.[DATA v2 DOI]) and unpack them into the `data/` folder
of this project, so that the folder structure is:

```
data/
└── cluster/sims/sims/
    ├── paper_tauy_grid_search_controls/
    ├── paper_tauy_grid_search_onlyscale/
    ├── paper_stimulation/
    ├── paper_stimulation_noscale/
    └── [other simulation folders]
```

DrWatson's `datadir()` then finds the files without any change to the scripts.
The Zenodo record also contains the source data of every figure panel as CSV files.
Its README lists which file belongs to which panel.

## Project structure

| Folder | Content |
|---|---|
| `src/` | Model, plasticity rules and helper functions |
| `scripts/` | Simulation and figure scripts |
| `data/` | Simulation results (download from Zenodo, see above) |
| `plots/` | Figures created by the figure scripts |

## Reproducing the figures

Each figure is created by one function. Run it from a Julia console in the activated project:

```julia
julia> include("scripts/figures.jl")
julia> makeFigure4()
```

## Rerunning the simulations

- `scripts/simulations.jl` contains the spiking neuron model, the plasticity rules and the
  parameters (Tables 2 and 3 of the article).

## Licence

The code is released under the MIT licence (see `LICENSE`).
The data on Zenodo are released under CC BY 4.0.

## Citation

If you use this code, please cite the article above and the archived code:

> Vlachos, P. E. and Triesch, J. (2026). Code for: Local competition and global
> regulation of synaptic resources as a unified framework for synaptic scaling (v1.0.0).
> Zenodo. https://doi.org/10.5281/zenodo.[CODE DOI]