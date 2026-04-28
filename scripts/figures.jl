using DrWatson
@quickactivate "unified-synaptic-scaling"

using Statistics
using LaTeXStrings
using GeometryBasics
using DifferentialEquations
using HypothesisTests
using Distributions
using ColorSchemes
using Colors
using Random
using GLMakie
using FileIO
using HDF5
using LsqFit

include(srcdir("utilities.jl"))
save_path = joinpath(plotsdir(), "Figures")

struct Scaling{T}
    w_max::T
    x_in::T
    y_tar::T
    tau_y::T
    tau_s::T
end

# From significance value to asterisks
function plot_p(p)
    if p < 0.001
        return L"***"
    elseif p < 0.01
        return L"**"
    elseif p < 0.05
        return L"*"
    else
        return L"\text{n.s.}"
    end
end

function computeRegime(x, τ, yT, u_max)
    (u_max * x < yT) && (return NaN)
    return (τ < 4 * ((x/yT) - (1/u_max))) ? 1.0 : 0.0
end

function analyticalΣ(τ_e, τ_a, τ_z, sigma_I; yT=1., I_0=1., u_max=100.)
    a12 = (yT / I_0 - u_max) / (τ_e * u_max * yT)
    a21 = I_0 / τ_a
    a22 = -1. / τ_a
    a23 = (yT / I_0) * I_0 * sigma_I / τ_a
    a33 = -1. / τ_z
    Δ   = (u_max - (yT / I_0)) / (τ_e * τ_a * u_max * yT)
    A   = 1. / (τ_z * τ_a) + 1. / τ_z^2 + Δ
    Σ_yy = a23^2 * a33 / (A * a22)
    Σ_uu = -a12 * a23^2 * (a22 + a33) / (A * a22 * a21)
    return Σ_yy, Σ_uu
end

sigmaI_N(N; sigma_x=1., sigma_w=1.) = sqrt(log1p((exp(sigma_x^2 + sigma_w^2) - 1.) / N))

# Define color-palette
colorgrad = ColorScheme([RGB(180/255, 70/255, 180/255),
RGB(120/255, 65/255, 240/255),
RGB(17/255, 103/255, 240/255),
RGB(3/255, 140/255, 155/255),
RGB(24/255, 155/255, 108/255),
RGB(88/255, 205/255, 124/255),
RGB(254/255, 200/255, 77/255),
RGB(254/255, 150/255, 70/255),
RGB(235/255, 119/255, 62/255),
RGB(233/255, 89/255, 62/255),
RGB(232/255, 62/255, 60/255),
RGB(182/255, 42/255, 55/255)]);

colorgrad_dull = ColorScheme([RGB(220/255, 130/255, 200/255),
RGB(120/255, 128/255, 255/255),
RGB(7/255, 168/255, 233/255),
RGB(3/255, 185/255, 195/255),
RGB(26/255, 196/255, 152/255),
RGB(198/255, 224/255, 189/255),
RGB(254/255, 220/255, 127/255),
RGB(254/255, 180/255, 120/255),
RGB(235/255, 159/255, 102/255),
RGB(233/255, 120/255, 82/255),
RGB(232/255, 92/255, 80/255),
RGB(197/255, 73/255, 84/255)]);

cm50 = colorschemes[:managua50];

####################################################################
####################################################################
####################################################################
# _____________ --- Figure 1 (analytical model) --- ______________ #
####################################################################
####################################################################
####################################################################
function makeFigure1()
    fig = Figure(size=(4000, 3200), figure_padding=50)

    g_model = fig[1:13, 1:12] = GridLayout()
    g_bifur = fig[1:8, 13:18] = GridLayout()
    g_phase = fig[1:8, 19:26] = GridLayout()
    
    g_resp = fig[9:15, 13:26] = GridLayout()

    g_var_y = fig[14:22,  1:12] = GridLayout()
    g_var_z = fig[16:22, 13:20] = GridLayout()
    g_largeN = fig[16:22, 21:26] = GridLayout()
    
    # Define text size parameters
    labelsize = 82
    ticklabelsize = 64
    legendlabelsize = 74
    colorbarlabelsize = 78
    colorbarticklabelsize = 64
    textsize = 74
    subplotlabelsize = 78
    
    # Define style parameters
    colorbarsize = 40
    markersize = 35
    linewidth = 8
    phaselinewidth = 4
    arrowsize = 35.
    density = .68

    ############################################### 
    ### 1.a. Model illustration 
    ###############################################
    img_model = load(assetpath(joinpath(datadir(), "model_illustration/model_illustration.png")))

    # img_width = 750
    # img_height = 840

    ax_model = Axis(g_model[1, 1], aspect=DataAspect(),
                # padding=0,
                xautolimitmargin = (0, 0),
                yautolimitmargin = (0, 0))
    image!(ax_model, rotr90(img_model))

    hidespines!(ax_model)
    hidedecorations!(ax_model)

    ###############################################
    ### 1.c. Bifurcation plot 
    ###############################################
    # Parameters
    yT = 1.
    umax = 2.
    τa = 1.
    x_vals = collect(0.1:.01:4.)
    τ_ratio = collect(0.:.01:10.)
    boundary = [4 * ((x/yT) - (1/umax)) for x in x_vals]    # Stability boundary
    
    # Classify region: oscillatory if τₑ < 4 * τₐ * (x/y_T - 1/w_max)
    Z = [computeRegime(x, τ, yT, umax) for x in x_vals, τ in τ_ratio]

    ax_bifur = Axis(g_bifur[1,1], #aspect=AxisAspect(.9),
            xlabel=L"I_0/y_T", xlabelsize=labelsize, 
            ylabel=L"\tau_\rho / \tau_y", ylabelsize=labelsize, ylabelrotation=π/2,
            xticks=([1, 2, 3, 4], [L"1", L"2", L"3", L"4"]), xticklabelsize=ticklabelsize,
            yticks=([0, 5, 10], [L"0", L"5", L"10"]), yticklabelsize=ticklabelsize,
            limits=(minimum(x_vals), maximum(x_vals), minimum(τ_ratio), maximum(τ_ratio)))
    #
    heatmap!(ax_bifur, x_vals, τ_ratio, Z, colormap=[(colorgrad[3], .55), (cm50[3], .9)], colorrange=(0,1), nan_color=(:gray20, 0.2))
    lines!(ax_bifur, x_vals, boundary; color=(colorgrad[10], 1.), linewidth=linewidth*2)
    lines!(ax_bifur, x_vals, boundary .+ .2; color=:black, linewidth=linewidth/3)
    lines!(ax_bifur, x_vals, boundary .- .2; color=:black, linewidth=linewidth/3)
    text!(ax_bifur, 1.8, 2., text=L"\text{oscillatory}", align=(:left,:center), color=:black, fontsize=textsize, rotation=π/6)
    text!(ax_bifur, .7, 7, text=L"\text{monotonic}", align=(:left,:center), color=:black, fontsize=textsize, rotation=π/6)
    # text!(ax_bifur, 2.9, 8, text=L"\tau_\rho^\ast", align=(:left,:center), color=:black, fontsize=textsize)
    text!(ax_bifur, .3, 1.5, text=L"\text{failed homeostasis}", align=(:left,:center), color=:black, fontsize=textsize, rotation=π/2)

    ###############################################
    ### 1.d. Phase plane analysis
    ###############################################
    f(x, y, P::Scaling) = Point2f(
        (1 - x / P.w_max) * (1 - y/P.y_tar) / P.tau_s, 
        (-y/P.tau_y) + P.x_in * x
    )

    ws_max = 2.1
    ws_min = 0.
    ys_max = 2.2
    ys_min = 0.
    step = .1

    ws = collect(ws_min:step:ws_max)
    ys = collect(ys_min:step:ys_max)

    P_osc = Scaling(2., 1., 1., 1., .5)
    f_osc(x, y) = f(x, y, P_osc)
    P_crit = Scaling(2., 1., 1., 1., 2.)
    f_crit(x, y) = f(x, y, P_crit)
    P_stb = Scaling(2., 1., 1., 1., 6.)
    f_stb(x, y) = f(x, y, P_stb)

    ax_osc = Axis(g_phase[2, 2:7],
            xticks=([0, 0.5, 1, 1.5, 2], [L"0", L"0.5", L"1", L"1.5", L"2"]), xticklabelsize=ticklabelsize,
            yticks=([0.5, 1, 1.5, 2], [L"0.5", L"1", L"1.5", L"2"]), yticklabelsize=ticklabelsize,
            limits=(0, 2.1, 0, 2.2))
    #
    streamplot!(ax_osc, f_osc, ws, ys, 
            colormap=cgrad(:copper, rev=true),
            density=density,
            arrow_size=arrowsize,
            linewidth=phaselinewidth)
    #
    lines!(ax_osc, ws, P_osc.x_in .* ws, linewidth=linewidth, color=(colorgrad[12], 1.), linestyle=:dash)
    lines!(ax_osc, ones(length(ys)) * P_osc.w_max, ys, linewidth=linewidth, color=:black)
    lines!(ax_osc, ws, ones(length(ws)) * P_osc.y_tar, linewidth=linewidth, color=:black, linestyle=:dash)

    ax_stb = Axis(g_phase[3, 2:7],
            xticks=([0, 0.5, 1, 1.5, 2], [L"0", L"0.5", L"1", L"1.5", L"2"]), xticklabelsize=ticklabelsize,
            yticks=([0.5, 1, 1.5, 2], [L"0.5", L"1", L"1.5", L"2"]), yticklabelsize=ticklabelsize,
            xlabel=L"\text{resource pool, } \rho", xlabelsize=labelsize,
            limits=(0, 2.1, 0, 2.2))
    #
    streamplot!(ax_stb, f_stb, ws, ys, 
            colormap=cgrad(:copper, rev=true),
            density=density,
            arrow_size=arrowsize,
            linewidth=phaselinewidth)
    #
    lines!(ax_stb, ws, P_stb.x_in .* ws, linewidth=linewidth, color=(colorgrad[12], 1.), linestyle=:dash)
    lines!(ax_stb, ones(length(ys)) * P_stb.w_max, ys, linewidth=linewidth, color=:black)
    lines!(ax_stb, ws, ones(length(ws)) * P_stb.y_tar, linewidth=linewidth, color=:black, linestyle=:dash)

    Colorbar(g_phase[1, 2:8], colormap=cgrad(:copper, rev=true),
            width=Relative(.7), vertical=false,
            ticks=([0, 1], [L"\text{weak}", L"\text{strong}"]),
            label=L"\text{derivative strength}", size=colorbarsize,
            labelsize=colorbarlabelsize, labelpadding=-20,
            ticklabelsize=colorbarticklabelsize)
    #
    linkxaxes!(ax_osc, ax_stb)
    hidexdecorations!(ax_osc, grid=false, ticks=false, label=true, ticklabels=true)

    for (i, (label, color)) in enumerate(zip([L"\tau_\rho \, < \, \tau_\rho^{\ast}", L"\tau_\rho \, > \, \tau_\rho^{\ast}"], [(cm50[3], .9), (colorgrad[3], .55)]))
        Box(g_phase[i+1, 8], color=color)
        Label(g_phase[i+1, 8], label, rotation=pi/2, tellheight=false, fontsize=textsize)
    end
    colgap!(g_phase, 7, 0)

    Label(g_phase[:, 1], L"\text{activity sensor, } y",
        rotation=0.5*π,
        fontsize=labelsize,
        padding = (0, 0, 5, 0))
    #
    ###############################################
    ### 1.e. Responses for varying inputs 
    ###############################################
    function sys!(du, u, p, t)
        w, y = u
        τe, τa, x, yT, wmax = p
        du[1] = ((1 - w / wmax) * (1 - y / yT)) / τe
        du[2] = (-y + x * w) / τa
    end

    yT = 1.
    τa = 1.
    wmax = 2.
    u0 = [1., 1.]
    tspan = (0.0, 25.0)
    x_vals = [.75, 1.5]
    τe_values = [.5, 1., 4., 6.]
    colors = [(cm50[8], .8), (colorgrad[3], .7)]
    lstyles = [:solid, (:dash, :dense), (:dashdot, :dense), :dot]

    ax_resp = Axis(g_resp[1, 1],
        xlabel=L"\text{time, } t", xlabelsize=labelsize,
        ylabel=L"\text{activity sensor, } y", ylabelsize=labelsize,
        xticks=([0, 5, 10, 15, 20], [L"0", L"5", L"10", L"15", L"20"]), xticklabelsize=ticklabelsize,
        yticks=([0.8, 1., 1.2, 1.4], [L"0.8", L"1", L"1.2", L"1.4"]), yticklabelsize=ticklabelsize,
        limits=(0., 16., 0.7, 1.47))
    #
    hlines!(ax_resp, [yT], color=:gray, linestyle=(:dash, :loose), linewidth=linewidth/2, label=L"y_T")
    for (x, color) in zip(x_vals, colors)
        for (τe, lstyle) in zip(τe_values, lstyles)
            p = (τe, τa, x, yT, wmax)
            prob = ODEProblem(sys!, u0, tspan, p)
            sol = solve(prob, Tsit5(); saveat=0.1)
            if x == x_vals[1] && τe == τe_values[2] || x == x_vals[2] && τe == τe_values[3]
                lines!(ax_resp, sol.t, sol[2, :], color=(colorgrad[10], 1.), linewidth=linewidth*1.2, linestyle=:solid, label=L"\tau_\rho^\ast")
            end
            lines!(ax_resp, sol.t, sol[2, :], color=color, linewidth=linewidth, linestyle=lstyle)
        end
    end
    axislegend(ax_resp, position=:rb, labelsize=legendlabelsize, patchsize=(linewidth*5, linewidth*5), merge=true, framevisible=false)
    gr_colors = [MarkerElement(marker=:circle, markersize=markersize, color=color) for color in colors]
    gr_linest = [LineElement(linewidth=linewidth, linestyle=lstyle, color=:gray) for lstyle in lstyles]
    Legend(g_resp[1, 2],
        [gr_colors, gr_linest],
        [[L"%$(x)" for x in x_vals], [L"%$(τe)" for τe in τe_values]],
        [L"\mathbf{I_0 / y_T}", L"\mathbf{\tau_\rho / \tau_y}"],
        orientation=:horizontal,
        labelsize=legendlabelsize, titlesize=legendlabelsize,
        patchsize=(linewidth*8, linewidth*8), nbanks=5,
        titleposition=:top, tellheight=false, tellwidth=false, groupgap=30
    )
    colsize!(g_resp, 1, Relative(0.75))

    ###############################################
    ### 1.f. Σ_yy and Σ_uu vs τ_e for varying τ_a 
    ###############################################
    τz = 1.
    sigma_I = .0167     # This if from the normalised FW-approximation (Fig. 1b)
    τa_vals = collect(.1:.1:10.)
    τe_vals = range(0.1, 100, length=600)

    # Discrete gradients
    y_colors = cgrad(:managua, round(Int, 1.5*length(τa_vals)), categorical=true)[1:length(τa_vals)]

    ax_var_y = Axis(g_var_y[1, 1], xscale=log10,
                xlabel=L"\tau_\rho", xlabelsize=labelsize,
                ylabel = L"\Sigma_{yy} \times 10^{-5}", ylabelsize=labelsize,
                xticks=([10^(-1), 10^0, 10^1, 10^2], [L"10^{-1}", L"10^0", L"10^1", L"10^2"]), xticklabelsize=ticklabelsize,
                yticks=([.00008, .00016, .00024], [L"8", L"16", L"24"]), yticklabelsize=ticklabelsize,
                limits=(.099, 100., 0., .00027))
    #
    for (i, τa) in enumerate(τa_vals)
        ys = [analyticalΣ(τe, τa, τz, sigma_I)[1] for τe in τe_vals]
        lines!(ax_var_y, τe_vals, ys, linewidth=linewidth, color=y_colors[i])
    end
    
    ax_var_u = Axis(g_var_y[2, 1], xscale=log10,
                xlabel=L"\tau_\rho", xlabelsize=labelsize,
                ylabel=L"\Sigma_{uu} \times 10^{-4}", ylabelsize=labelsize,
                xticks=([10^(-1), 10^0, 10^1, 10^2], [L"10^{-1}", L"10^0", L"10^1", L"10^2"]), xticklabelsize=ticklabelsize,
                yticks=([.0004, .0008, .0012], [L"4", L"8", L"12"]), yticklabelsize=ticklabelsize,
                limits=(.099, 100., .0, .0015))
    #
    for (i, τa) in enumerate(τa_vals)
        ys = [analyticalΣ(τe, τa, τz, sigma_I)[2] for τe in τe_vals]
        lines!(ax_var_u, τe_vals, ys, linewidth=linewidth, color=y_colors[i])
    end
 
    Colorbar(g_var_y[:, 2], colormap=y_colors,
             height=Relative(.7),
             ticks=([.1, .5, 1.], [L"1", L"5", L"10"]),
             label=L"\tau_y", size=colorbarsize,
             labelsize=colorbarlabelsize, labelpadding=-20,
             ticklabelsize=colorbarticklabelsize)
    #
    linkxaxes!(ax_var_y, ax_var_u)
    hidexdecorations!(ax_var_y, grid=false, ticks=false, label=true, ticklabels=true)

    colsize!(g_var_y, 1, Relative(0.9))
    colgap!(g_var_y, 1, Relative(0.05))

    ###############################################
    ### 1.g. non-monotonic U-shape
    ###############################################
    τa = 1.
    τe_vals = collect(.1:.1:10.)
    τz_vals = range(0.05, 100, length=600)
 
    z_colors = cgrad(:managua, round(Int, 2*length(τe_vals)), categorical=true, rev=true)[10:120]
 
    ax_var_z = Axis(g_var_z[1, 1], xscale=log10,
                xlabel=L"\tau_z", xlabelsize=labelsize,
                ylabel=L"\Sigma_{yy} \times 10^{-5}", ylabelsize=labelsize,
                xticks=([10^(-1), 10^0, 10^1, 10^2], [L"10^{-1}", L"10^0", L"10^1", L"10^2"]), xticklabelsize=ticklabelsize,
                yticks=([0., .00005, .0001, .00015], [L"0", L"5", L"10", L"15"]), yticklabelsize=ticklabelsize,
                limits=(0.05, 100., 0., 0.00018))
    #
    for (i, τe) in enumerate(τe_vals)
        ys = [analyticalΣ(τe, τa, τz, sigma_I)[1] for τz in τz_vals]
        lines!(ax_var_z, τz_vals, ys, linewidth=linewidth, color=z_colors[i])
    end
 
    Colorbar(g_var_z[1, 2], colormap=z_colors,
             height=Relative(.7),
             ticks=([.1, .5, 1.], [L"1", L"5", L"10"]),
             label=L"\tau_\rho / \tau_y", size=colorbarsize,
             labelsize=colorbarlabelsize, labelpadding=-20,
             ticklabelsize=colorbarticklabelsize)
    #
    colsize!(g_var_z, 1, Relative(0.9))
    colgap!(g_var_z, 1, Relative(0.05))

    ###############################################
    ### 1.h. Σs for large N
    ###############################################
    τe  = 4.
    τa  = 1.
    τz  = 1.
    N_vals = exp.(range(log(5.), log(10000.), length=500))
 
    Σ_yy_N = [analyticalΣ(τe, τa, τz, sigmaI_N(N))[1] for N in N_vals]
    Σ_uu_N = [analyticalΣ(τe, τa, τz, sigmaI_N(N))[2] for N in N_vals]
    ref_N  = Σ_yy_N[1] .* (N_vals[1] ./ N_vals)   # anchored 1/N reference
  
    ax_largeN = Axis(g_largeN[1, 1], xscale=log10, yscale=log10,
                xlabel=L"N", xlabelsize=labelsize,
                ylabel=L"\text{variance}", ylabelsize=labelsize,
                xticks=([10^1, 10^2, 10^3, 10^4], [L"10^1", L"10^2", L"10^3", L"10^4"]), xticklabelsize=ticklabelsize,
                yticks=([10^(-4), 10^(-3), 10^(-2), 10^(-1)], [L"10^{-4}", L"10^{-3}", L"10^{-2}", L"10^{-1}"]), yticklabelsize=ticklabelsize,
                limits=(5., 10000., nothing, nothing))
    #
    lines!(ax_largeN, N_vals, Σ_yy_N, linewidth=linewidth, color=(cm50[20], 1.), label=L"\Sigma_{yy}")
    lines!(ax_largeN, N_vals, Σ_uu_N, linewidth=linewidth, color=(cm50[35], 1.), label=L"\Sigma_{uu}")
    lines!(ax_largeN, N_vals, ref_N, linewidth=linewidth, color=:grey60, linestyle=:dash, label=L"\propto 1/N")
    axislegend(ax_largeN, position=:rt, labelsize=ticklabelsize, patchsize=(linewidth*5, linewidth*5), framevisible=false)
    ###########################################################################
    # Add subplot labels
    Label(g_model[1, 1, TopLeft()], L"\textbf{a}",
        fontsize=subplotlabelsize,
        font=:bold,
        padding=(0, 150, 5, 0),
        halign=:right)
    #
    Label(g_bifur[1, 1, TopLeft()], L"\textbf{b}",
            fontsize=subplotlabelsize,
            font=:bold,
            padding=(0, 150, 5, 0),
            halign=:right)
    #
    Label(g_phase[1, 1, TopLeft()], L"\textbf{c}",
            fontsize=subplotlabelsize,
            font=:bold,
            padding=(0, 50, 5, 0),
            halign=:right)
    #
    Label(g_resp[1, 1, TopLeft()], L"\textbf{d}",
            fontsize=subplotlabelsize,
            font=:bold,
            padding=(0, 150, 5, 0),
            halign=:right)
    #
    Label(g_var_y[1, 1, TopLeft()], L"\textbf{e}",
            fontsize=subplotlabelsize,
            font=:bold,
            padding=(0, 150, 5, 0),
            halign=:right)
    #
    Label(g_var_z[1, 1, TopLeft()], L"\textbf{f}",
            fontsize=subplotlabelsize,
            font=:bold,
            padding=(0, 150, 5, 0),
            halign=:right)
    #
    Label(g_largeN[1, 1, TopLeft()], L"\textbf{g}",
            fontsize=subplotlabelsize,
            font=:bold,
            padding=(0, 150, 5, 0),
            halign=:right)
    #
    rowgap!(fig.layout, 8, Relative(0.02))
    rowgap!(fig.layout, 13, Relative(0.02))
    rowgap!(fig.layout, 15, Relative(0.02))
    colgap!(fig.layout, 18, Relative(0.02))
    colgap!(fig.layout, 20, Relative(0.02))


    (!isdir(save_path)) && (mkpath(save_path))
    save(joinpath(save_path, string("figure_1.png")), fig)
    # img = GLMakie.colorbuffer(fig.scene)
    # save(joinpath(save_path, string("figure_1.tiff")), img)
end


####################################################################
####################################################################
####################################################################
# _________ --- Figure 2 (Replication and numeric) --- ___________ #
####################################################################
####################################################################
####################################################################

function makeFigure2()
    fig = Figure(size=(4000, 3200), figure_padding=100)
 
    g_repl = fig[1:9,  1:8] = GridLayout()
    g_coll = fig[1:5,  9:15] = GridLayout()
    g_error = fig[1:5, 16:22] = GridLayout()
    
    g_meta = fig[10:14,  1:8] = GridLayout()

    g_plast = fig[6:9, 9:15] = GridLayout()
    g_sust = fig[10:14, 9:15] = GridLayout()
    g_brief = fig[6:14, 16:22] = GridLayout()

    # Define text size parameters
    labelsize = 82
    ticklabelsize = 64
    legendlabelsize = 74
    textsize = 78
    subplotlabelsize = 78
    
    # Define style parameters
    colorbarsize = 40
    markersize = 35
    linewidth = 8

    ###############################################
    ### 1.a. Replication of experimental data
    ###############################################
    # --- Load data
    save_name = "fitted_params_Ibata_soma_highres"
    folder_name = "Ibata"
    save_folder = datadir("cluster", folder_name)
    fid = h5open(joinpath(save_folder, save_name), "r")
    results_local = read(fid["results/result"])
    tes_local = read(fid["results/tau_e"])
    tas_local = read(fid["results/tau_a"])
    close(fid)

    save_name = "fitted_params_Ibata_bath_highres"
    folder_name = "Ibata"
    save_folder = datadir("cluster", folder_name)
    fid = h5open(joinpath(save_folder, save_name), "r")
    results_bath = read(fid["results/result"])
    tes_bath = read(fid["results/tau_e"])
    tas_bath = read(fid["results/tau_a"])
    close(fid)

    save_name = "fitted_params_Turrigiano"
    folder_name = "turrigiano"
    save_folder = datadir("cluster", folder_name)
    fid = h5open(joinpath(save_folder, save_name), "r")
    results_tur = read(fid["results/result"])
    tes_tur = read(fid["results/tau_e"])
    tas_tur = read(fid["results/tau_a"])
    close(fid)
    ###############################################
    # --- Define functions
    pwrlaw_offset(x, p) = p[1] .* (x .^ p[2]) .+ p[3]
    tau_crit(x) = 4 .* x

    # Collect the indices of the data points of interest
    # --- Local ---
    N_data_points = count(results_local .> 0)
    indices_te = zeros(Int, N_data_points)
    indices_ta = zeros(Int, N_data_points)

    indx = 1
    for tai in eachindex(tas_local)
        for tei in eachindex(tes_local)
            (results_local[tei, tai] == 0) && (continue)
            indices_te[indx] = tei
            indices_ta[indx] = tai
            indx += 1
        end 
    end

    # find only the meaningful indices (mean across y axis)
    x_local = zeros(length(unique(indices_ta)))
    y_local = zeros(length(x_local))
    indx = 1
    for (ii, tai) in enumerate(unique(indices_ta))
        indxs_a = findall(i->i==tai, indices_ta)
        x_local[ii] = tas_local[tai]
        y_local[ii] = mean(tes_local[indices_te[indx:(indx+length(indxs_a)-1)]])
        indx = indx + length(indxs_a)
    end

    x_local ./= 3_600_000   # This contains τₑ
    y_local ./= 3_600_000   # This contains τₐ

    fit_params = LsqFit.curve_fit(pwrlaw_offset, y_local, x_local, [0., 1., 0.])
    plo_local_a, plo_local_b, plo_local_c = fit_params.param


    # --- Bath ---
    N_data_points = count(results_bath .> 0)
    indices_te = zeros(Int, N_data_points)
    indices_ta = zeros(Int, N_data_points)

    indx = 1
    for tai in eachindex(tas_bath)
        for tei in eachindex(tes_bath)
            (results_bath[tei, tai] == 0) && (continue)
            indices_te[indx] = tei
            indices_ta[indx] = tai
            indx += 1
        end 
    end

    # find only the meaningful indices (mean across y axis)
    x_bath = zeros(length(unique(indices_ta)))
    y_bath = zeros(length(x_bath))
    indx = 1
    for (ii, tai) in enumerate(unique(indices_ta))
        indxs_a = findall(i->i==tai, indices_ta)
        x_bath[tai] = tas_bath[tai]
        y_bath[tai] = mean(tes_bath[indices_te[indx:(indx+length(indxs_a)-1)]])
        indx = indx + length(indxs_a)
    end

    x_bath ./= 3_600_000    # This contains τₑ
    y_bath ./= 3_600_000    # This contains τₐ

    fit_params = LsqFit.curve_fit(pwrlaw_offset, y_bath, x_bath, [0., 1., 0.])
    plo_bath_a, plo_bath_b, plo_bath_c = fit_params.param

    # --- Turrigiano ---
    N_data_points = count(results_tur .> 0)
    indices_te = zeros(Int, N_data_points)
    indices_ta = zeros(Int, N_data_points)

    indx = 1
    for tai in eachindex(tas_tur)
        for tei in eachindex(tes_tur)
            (results_tur[tei, tai] == 0) && (continue)
            indices_te[indx] = tei
            indices_ta[indx] = tai
            indx += 1
        end 
    end

    # find only the meaningful indices (mean across y axis)
    x_tur = zeros(length(unique(indices_ta)))
    y_tur = zeros(length(x_tur))
    indx = 1
    for (ii, tai) in enumerate(unique(indices_ta))
        indxs_a = findall(i->i==tai, indices_ta)
        x_tur[ii] = tas_tur[tai]
        y_tur[ii] = mean(tes_tur[indices_te[indx:(indx+length(indxs_a)-1)]])
        indx = indx + length(indxs_a)
    end

    x_tur ./= 3_600_000    # This contains τₑ
    y_tur ./= 3_600_000    # This contains τₐ

    fit_params = LsqFit.curve_fit(pwrlaw_offset, y_tur, x_tur, [0., 1., 0.])
    plo_tur_a, plo_tur_b, plo_tur_c = fit_params.param

    colors_ttx = [(colorgrad_dull[3], 1.), (colorgrad[4], 1.), (colorgrad[5], 1.)]   # top, mid, bottom

    ###############################################
    # --- Make the plots
    # --- Ibata et al. (2008) - (somatic TTX)
    ax_local = Axis(g_repl[1, 1], 
            xticks=([.5, 1., 1.5, 2., 2.5], [L"0.5", L"1", L"1.5", L"2", L"2.5"]), xticklabelsize=ticklabelsize, 
            yticks=([3, 6, 9, 12], [L"3", L"6", L"9", L"12"]), yticklabelsize=ticklabelsize,
            xgridvisible=true, ygridvisible=true, limits=(.017, 2.4, 0, 11.))
    #
    heatmap!(ax_local, tes_local ./ 3_600_000., tas_local ./3_600_000., results_local .> 0, colormap=[:white, colors_ttx[1]])
    lines!(ax_local, tes_local ./ 3_600_000, pwrlaw_offset(tes_local ./ 3_600_000, [plo_local_a, plo_local_b, plo_local_c]), linewidth=linewidth, color=:darkblue, label=L"\tau_y = %$(round(plo_local_a, digits=2)) \, \tau_\rho^{%$(round(plo_local_b, digits=2))} %$(round(plo_local_c, digits=2))") #color=(colorgrad[3], 1.),
    lines!(ax_local, y_local, x_local, linestyle=(:dash, :loose), color=(colorgrad[7], 1.), linewidth=linewidth, label=L"\text{data points}")
    axislegend(ax_local, position=:rt, labelsize=legendlabelsize, patchlinewidth=linewidth*10, patchsize=(linewidth*8, linewidth*8))
    lines!(ax_local, tau_crit(-1:3), -1:3, color=(:darkred, 1.), linestyle=:dash, linewidth=linewidth)
    text!(ax_local, .2, .1, text=L"\tau_\rho^\ast", fontsize=textsize, color=(:darkred, 1.))
    text!(ax_local, 2.35, 4.9, text=L"\textit{somatic TTX}", fontsize=textsize*.9, align=(:right, :bottom))
    ###############################################
    # --- Ibata et al. (2008) - (bath TTX)
    ax_bath = Axis(g_repl[2, 1], 
            ylabel=L"\tau_y \text{ (h)}", ylabelsize=labelsize,
            xticks=([1., 2., 3., 4., 5., 6.], [L"1", L"2", L"3", L"4", L"5", L"6"]), xticklabelsize=ticklabelsize, 
            yticks=([0, 10, 20], [L"0", L"10", L"20"]), yticklabelsize=ticklabelsize,
            xgridvisible=true, ygridvisible=true, limits=(.017, 5.9, 0, 23.))
    #
    heatmap!(ax_bath, tes_bath ./ 3_600_000., tas_bath ./3_600_000., results_bath .> 0, colormap=[:white, colors_ttx[2]])
    lines!(ax_bath, tes_bath ./ 3_600_000, pwrlaw_offset(tes_bath ./ 3_600_000, [plo_bath_a, plo_bath_b, plo_bath_c]), linewidth=linewidth, color=:darkblue, label=L"\tau_y = %$(round(plo_bath_a, digits=2)) \, \tau_\rho^{%$(round(plo_bath_b, digits=2))} %$(round(plo_bath_c, digits=2))") #color=(colorgrad[3], 1.),
    lines!(ax_bath, y_bath, x_bath, linestyle=(:dash, :loose), color=(colorgrad[7], 1.), linewidth=linewidth, label=L"\text{data points}")
    axislegend(ax_bath, position=:rt, labelsize=legendlabelsize, patchlinewidth=linewidth*10, patchsize=(linewidth*8, linewidth*8))
    lines!(ax_bath, tau_crit(-1:7), -1:7, color=(:darkred, 1.), linestyle=:dash, linewidth=linewidth)
    text!(ax_bath, .3, .2, text=L"\tau_\rho^\ast", fontsize=textsize, color=(:darkred, 1.))
    text!(ax_bath, 5.75,  10., text=L"\textit{bath TTX}", fontsize=textsize*.9, align=(:right, :bottom))
    ###########################################################################
    # --- Turrigiano et al. (1998)
    ax_tur = Axis(g_repl[3, 1], 
            xlabel=L"\tau_\rho \text{ (h)}", xlabelsize=labelsize,
            xticks=([5, 10, 15, 20], [L"5", L"10", L"15", L"20"]), xticklabelsize=ticklabelsize, 
            yticks=([0, 50, 100, 150], [L"0", L"50", L"100", L"150"]), yticklabelsize=ticklabelsize,
            xgridvisible=true, ygridvisible=true, limits=(1., 23., 0, 150.5))
    #
    heatmap!(ax_tur, tes_tur ./ 3_600_000., tas_tur ./3_600_000., results_tur .> 0, colormap=[:white, colors_ttx[3]])
    lines!(ax_tur, tes_tur ./ 3_600_000, pwrlaw_offset(tes_tur ./ 3_600_000, [plo_tur_a, plo_tur_b, plo_tur_c]), linewidth=linewidth, color=:darkblue, label=L"\tau_y = %$(round(plo_tur_a, digits=1)) \, \tau_\rho^{%$(round(plo_tur_b, digits=2))} %$(round(plo_tur_c, digits=1))") #color=(colorgrad[3], 1.),
    lines!(ax_tur, y_tur, x_tur, linestyle=(:dash, :loose), color=(colorgrad[7], 1.), linewidth=linewidth, label=L"\text{data points}")
    axislegend(ax_tur, position=:rt, labelsize=legendlabelsize, patchlinewidth=linewidth*10, patchsize=(linewidth*8, linewidth*8))
    lines!(ax_tur, tau_crit(-1:8), -1:8, color=(:darkred, 1.), linestyle=:dash, linewidth=linewidth)
    text!(ax_tur, 2., 1.5, text=L"\tau_\rho^\ast", fontsize=textsize, color=(:darkred, 1.))
    text!(ax_tur, 22.5, 66, text=L"\textit{bath TTX}", fontsize=textsize*.9, align=(:right, :bottom))
    ###############################################
    # --- Labels
    Label(g_repl[1, :, Top()], L"\text{w/ astrocytes}", valign = :bottom,
        fontsize=textsize,
        padding = (0, 0, 5, 0))
    #
    Label(g_repl[3, :, Top()], L"\text{w/o astrocytes}", valign = :bottom,
        fontsize=textsize,
        padding = (0, 0, 5, 0))
    #
    ###############################################
    ### 1.b. Data-collapse plot 
    ###############################################
    # Collapse data
    ta_col_local = x_local .+ plo_local_c
    te_col_local = y_local ./ plo_local_a

    ta_col_bath = x_bath .+ plo_bath_c
    te_col_bath = y_bath ./ plo_bath_a

    ta_col_tur = x_tur .+ plo_tur_c
    te_col_tur = y_tur ./ plo_tur_a

    ax_coll = Axis(g_coll[1, 1], aspect=AxisAspect(1.3),
            xlabel=L"\tau_\rho + k \text{ (h)}", xlabelsize=labelsize,
            ylabel=L"\tau_y / c \text{ (h}^{-\lambda}\text{)}", ylabelsize=labelsize,
            xticks=([0, .2, .4, .6, .8], [L"0", L"0.2", L"0.4", L"0.6", L"0.8"]), xticklabelsize=ticklabelsize,
            yticks=([2., 4., 6., 8., 10], [L"2", L"4", L"6", L"8", L"10"]), yticklabelsize=ticklabelsize,
            limits=(0, .98, -0.01, 10.2))
    #
    lines!(ax_coll, te_col_local, ta_col_local, color=colors_ttx[1], linewidth=linewidth, label=L"\text{somatic  (w/ astr.)}")
    lines!(ax_coll, te_col_bath, ta_col_bath, color=colors_ttx[2], linewidth=linewidth, label=L"\text{bath (w/ astr.)}")
    lines!(ax_coll, te_col_tur, ta_col_tur, color=colors_ttx[3], linewidth=linewidth, label=L"\text{bath (w/o astr.)}")
    axislegend(ax_coll, position=:rt, labelsize=legendlabelsize, patchsize=(linewidth*8, linewidth*8))
    
    ###############################################
    ### 1.c. Approximation error
    ###############################################
    f_exct(t, τ_s, τ_y, w_max) = (τ_s * w_max * t)/(τ_y * (exp(-t/τ_y) - 1) + t)
    f_aprx(t, τ_s, τ_y, w_max) = (2 * τ_s * τ_y * w_max)/t + (2 * τ_s * w_max)/3
    error(t, τ_s, τ_y, w_max) = f_exct(t, τ_s, τ_y, w_max) - f_aprx(t, τ_s, τ_y, w_max)

    w_max = 2.
    τ_s = 2.
    τ_y = 1.
    dt = .01
    tspan = 0.:dt:16.1

    error_measure = zeros(length(tspan))
    for (tti, ttv) in enumerate(tspan[2:end])
        error_measure[tti+1] = error(ttv, τ_s, τ_y, w_max)
    end
    error_measure[isnan.(error_measure)] .= 0

    ax_laurent = Axis(g_error[4:5, 1:5], ylabel=L"\tau_s \text{ (h)}", xlabel=L"\text{time, } t \text{ (h)}", ylabelsize=labelsize, xlabelsize=labelsize,
                xticks=([0, 3*τ_y, 5, 10, 15], [L"0", L"3\tau_y", L"5", L"10", L"15"]),
                yticks=([5, 15], [L"5", L"15"]),
                xticklabelsize=ticklabelsize, yticklabelsize=ticklabelsize, limits=(0., 16.1, 0.3, 20.3))
    # Overlay the colored gradients
    lines!(ax_laurent, tspan, f_exct.(tspan, τ_s, τ_y, w_max), linewidth=linewidth, color=(colorgrad[6], 1.), label=L"\text{exact}")
    lines!(ax_laurent, tspan, f_aprx.(tspan, τ_s, τ_y, w_max), linewidth=linewidth, color=(colorgrad[4], 1.), label=L"\text{approx}")
    vlines!(ax_laurent, 3*τ_y, linewidth=linewidth, color=:gray, linestyle=:dash)

    ax_laurent_error = Axis(g_error[4:5, 1:5], ylabel=L"\text{error, }\epsilon \text{ (h)}", ylabelsize=labelsize, ylabelcolor=colorgrad[12],
                yaxisposition=:right,
                yticks=([0, .5, 1], [L"0", L"0.5", L"1"]), yticklabelcolor=colorgrad[12],
                yticklabelsize=ticklabelsize, limits=(0., 16.1, 0., maximum(error_measure)))
    # The second axis on the right
    lines!(ax_laurent_error, tspan, error_measure, linewidth=linewidth, linestyle=:dash, label=L"\text{error, }\epsilon \text{ (h)}", color=tspan, colormap=:coolwarm)

    axislegend(ax_laurent, position=(.95, .55), labelsize=legendlabelsize*.95, patchsize=(linewidth*10, linewidth*10), orientation=:horizontal)
    hidespines!(ax_laurent_error)
    hidexdecorations!(ax_laurent_error)
    hideydecorations!(ax_laurent_error, grid=true, ticks=false, label=false, ticklabels=false)

    ###########################################################################
    # Plot comparing timescale τ_s and its Laurent approximation
    τ_s = 0.:.1:2.
    τ_y = 0.:.1:2.
    tspan = 0.:dt:10.

    z_vals = zeros(length(tspan), length(τ_s), length(τ_y))
    for (tyi, tyv) in enumerate(τ_y)
        for (tsi, tsv) in enumerate(τ_s)
            for (tti, ttv) in enumerate(tspan[2:end])
                z_vals[tti+1, tsi, tyi] = f_exct.(ttv, tsv, tyv, w_max) .- f_aprx.(ttv, tsv, tyv, w_max)
            end
        end
    end

    ax_epsilon = Axis3(g_error[1:3, 1:5], xlabel=L"\text{time, } t \text{ (h)}", ylabel=L"\tau_\rho \text{ (h)}", zlabel=L"\tau_y \text{ (h)}",
                ylabelrotation=(3.7/2)*π,
                zlabelrotation=(1/2)*π,
                xticklabelsize=ticklabelsize, yticklabelsize=ticklabelsize, zticklabelsize=ticklabelsize,
                xticks=([3, 6, 9], [L"3", L"6", L"9"]),
                yticks=([0, 1, 1.9], [L"0", L"1", L"2"]),
                zticks=([0, 1, 2], [L"0", L"1", L"2"]),
                azimuth=-.77*π,
                xlabelsize=labelsize, ylabelsize=labelsize, zlabelsize=labelsize,
                xlabeloffset=100, ylabeloffset=100, zlabeloffset=140,
                limits=(0, 10., 0., 2., 0., 2.))
    pl = volume!(ax_epsilon, (minimum(tspan), maximum(tspan)), (minimum(τ_s), maximum(τ_s)), (minimum(τ_y), maximum(τ_y)), z_vals, transparency=true, alpha=0.9, inspectable=true, absorption=.5, colormap=:coolwarm)
    Colorbar(g_error[1:3, 5], pl, label=L"\text{error, }\epsilon \text{ (h)}", height=Relative(.6), labelsize=labelsize, labelrotation=.5*π, ticks=([0, .5, 1], [L"0", L"0.5", L"1"]), ticklabelsize=ticklabelsize, size=colorbarsize, ticklabelcolor=colorgrad[12], labelcolor=colorgrad[12])
    rowgap!(g_error, 3, Relative(0.25))

    ###############################################
    ### 1.d. Metaplasticity / BCM theory
    ###############################################
    y = 0.:0.01:2.
    θ = 1.
    x_val = 1.
    y_est = [.5, 1., 1.5]
    y_tar = 1.

    dW = [1 - i/j for i in y_est, j in y_tar] # This represents 1-y/y_tar

    # Bellow dim1 is y and dim2 is y_tar
    dw = [(x_val * (i - θ) + j) for i in y, j in dW]

    # Define colorgrad to map distance to colors
    cs = cgrad(:coolwarm, 256, categorical=false);
    color_per_dw(x) = get(cs, .5 + .5 * tanh(x))

    ax_meta = Axis(g_meta[2, 1], aspect=AxisAspect(1.9),
            xlabel=L"\text{postsynaptic activity, } y", xlabelsize=labelsize,
            ylabel=L"\text{effective weight change}", ylabelsize=labelsize,
            xticks=([0.25, .625, 1., 1.375, 1.75], [L"\text{decreased}", L"\longleftarrow", L"\text{baseline}", L"\longrightarrow", L"\text{increased}"]),
            yticks=([minimum(tanh.(dw)) * .53, maximum(tanh.(dw)) * .6], [L"\text{LTD}", L"\text{LTP}"]),
            xticklabelsize=ticklabelsize, yticklabelsize=ticklabelsize, yticklabelrotation=π/2,
            xminorticks=[1.], xminorticksvisible=true, xminorticksize=5,
            xticksvisible=false, xticklabelpad=10, xgridvisible=false,
            yminorticks=[0.], yminorticksvisible=true, yminorticksize=5, yticklabelalign=(:center, :center),
            yticksvisible=false, yticklabelpad=40, ygridvisible=false, limits=(0., 2., minimum(tanh.(dw)), maximum(tanh.(dw))))
    lines!(ax_meta, y, tanh.(dw[:, 1]), color=color_per_dw.(dw[:, 1]), linewidth=linewidth)
    lines!(ax_meta, y, tanh.(dw[:, 2]), color=color_per_dw.(dw[:, 2]), linewidth=linewidth)
    lines!(ax_meta, y, tanh.(dw[:, 3]), color=color_per_dw.(dw[:, 3]), linewidth=linewidth)
    hlines!(ax_meta, 0., linestyle=(:dash, 10), color=:black, linewidth=linewidth)
    vlines!(ax_meta, θ, linestyle=(:dot, 5), color=:gray, linewidth=linewidth)
    scatter!(ax_meta, y[1:30:end], tanh.(dw[:, 1])[1:30:end], color=color_per_dw.(dw[1:30:end, 1]), marker=:utriangle, markersize=markersize, label=L"\text{upscaling}")
    scatter!(ax_meta, y[1:30:end], tanh.(dw[:, 2])[1:30:end], color=color_per_dw.(dw[1:30:end, 2]), marker=:circle, markersize=markersize, label=L"\text{homeostatic set-point}")
    scatter!(ax_meta, y[1:30:end], tanh.(dw[:, 3])[1:30:end], color=color_per_dw.(dw[1:30:end, 3]), marker=:dtriangle, markersize=markersize, label=L"\text{downscaling}")
    
    Legend(g_meta[1, 1],
        [MarkerElement(marker=:utriangle, markersize=markersize, color=:darkgray),
         MarkerElement(marker=:circle, markersize=markersize, color=:darkgray),
         MarkerElement(marker=:dtriangle, markersize=markersize, color=:darkgray)],
        [L"\text{upscaling}", L"\text{homeostatic set-point}", L"\text{downscaling}"],
        orientation=:horizontal,
        labelsize=legendlabelsize, titlesize=legendlabelsize,
        patchsize=(linewidth*8, linewidth*8), nbanks=5,
        titleposition=:top, tellheight=false, tellwidth=false
    )
    rowsize!(g_meta, 1, Relative(0.3))
    rowgap!(g_meta, 1, Relative(0.05))

    ###############################################
    ### 2.e. Model comparisson: FR Homeostasis
    ###############################################
    data = joinpath(datadir(), "paper", "numeric_stdp_homeostasis")

    ###########################################################################
    # --- Load model data ---
    data_folder = joinpath(data, "monotonic")
    sim_names = readdir(data_folder)
    data_mono = wload(datadir(data_folder, sim_names[1]))

    data_folder = joinpath(data, "critical")
    sim_names = readdir(data_folder)
    data_crit = wload(datadir(data_folder, sim_names[1]))

    data_folder = joinpath(data, "oscillatory")
    sim_names = readdir(data_folder)
    data_osc = wload(datadir(data_folder, sim_names[1]))

    data_folder = joinpath(data, "conventional")
    sim_names = readdir(data_folder)
    data_conv = wload(datadir(data_folder, sim_names[1]))

    # Some parameters
    T = round(Int, 7.56e7)  # Corresponds to 21 hours
    bin_size =  180_000 #200  # ms
    
    # # Binned rates
    bin_trace_crit = binRates(data_crit["results/times"], 0.:T; binsize=bin_size);
    bin_trace_mono = binRates(data_mono["results/times"], 0.:T; binsize=bin_size);
    bin_trace_osc = binRates(data_osc["results/times"], 0.:T; binsize=bin_size);
    bin_trace_conv = binRates(data_conv["results/times"], 0.:T; binsize=bin_size);
    x_bins = range(0, 21, length=length(bin_trace_crit))
    
    ax_plast_top = Axis(g_plast[2, 1],
                    xticklabelsize=ticklabelsize, yticklabelsize=ticklabelsize,
                    yticks=([200], [L"200"]))
    #
    ax_plast_bottom = Axis(g_plast[3, 1], xlabel=L"\text{simulation time (h)}",
                    ylabel=L"\text{    firing rate (Hz)}", ylabelsize=labelsize, xlabelsize=labelsize,
                    xticklabelsize=ticklabelsize, yticklabelsize=ticklabelsize,
                    xticks=([2.77, 5.77, 8.77, 11.77, 14.77], [L"0", L"3", L"6", L"9", L"12"]),
                    yticks=([3, 50, 100], [L"\textbf{3}", L"50", L"100"]))
    #

    y_lims = Observable(((.1, 120.9), (121., 320.0)))

    on(y_lims) do (bottom, top)
        ylims!(ax_plast_bottom, bottom)
        ylims!(ax_plast_top, top)
        rowsize!(g_plast, 2, Relative(0.12))
        rowsize!(g_plast, 3, Relative(0.5))
        rowgap!(g_plast, 1, Relative(0.01))
    end

    hidexdecorations!(ax_plast_top, grid=false)
    ax_plast_top.bottomspinevisible = false; ax_plast_bottom.topspinevisible = false
    linkxaxes!(ax_plast_top, ax_plast_bottom); rowgap!(g_plast, 10)
    plt_angle = pi/8; linelength = 30

    segments = lift(
            @lift($(ax_plast_top.yaxis.attributes.endpoints)[1]),
            @lift($(ax_plast_bottom.yaxis.attributes.endpoints)[2]),
            @lift($(ax_plast_top.elements[:yoppositeline][1])[1]),
            @lift($(ax_plast_bottom.elements[:yoppositeline][1])[2]),
        ) do p1, p2, p3, p4
        ps = Point2f[p1, p2, p3, p4]
        
        map(ps) do p
            a = p + Point2f(cos(plt_angle), sin(plt_angle)) * 0.5 * linelength
            b = p - Point2f(cos(plt_angle), sin(plt_angle)) * 0.5 * linelength
            (a, b)
        end
    end

    linesegments!(fig.scene, segments, color=:black)

    # Plots
    vspan!(ax_plast_bottom, -1., 2.77, ymin=0., ymax=1., color=(:gray, .15))
    lines!(ax_plast_bottom, x_bins, bin_trace_conv, linewidth=linewidth, color=(colorgrad[5], 1.), label=L"\text{synapse-specific}")
    lines!(ax_plast_bottom, x_bins, bin_trace_mono, linewidth=linewidth, color=(colorgrad_dull[3], 1.), label=L"\text{monotonic}")
    lines!(ax_plast_bottom, x_bins, bin_trace_crit, linewidth=linewidth, color=(colorgrad_dull[11], 1.), label=L"\text{critical}")
    lines!(ax_plast_bottom, x_bins, bin_trace_osc, linewidth=linewidth, color=(colorgrad_dull[9], 1.), label=L"\text{oscillatory}")
    hlines!(ax_plast_bottom, 3, linestyle=:dash, linewidth=linewidth, color=(:gray, 1.))
    text!(ax_plast_bottom, 2.5, 30., text=L"\text{no STDP}", rotation=.5*π, fontsize=textsize*.8, color=:gray20)

    vspan!(ax_plast_top, -1., 2.77, ymin=0., ymax=1., color=(:gray, .15))
    lines!(ax_plast_top, x_bins, bin_trace_conv, linewidth=linewidth, color=(colorgrad[5], 1.), label=L"\text{synapse-specific}")
    lines!(ax_plast_top, x_bins, bin_trace_mono, linewidth=linewidth, color=(colorgrad_dull[3], 1.), label=L"\text{monotonic}")
    lines!(ax_plast_top, x_bins, bin_trace_crit, linewidth=linewidth, color=(colorgrad_dull[11], 1.), label=L"\text{critical}")
    lines!(ax_plast_top, x_bins, bin_trace_osc, linewidth=linewidth, color=(colorgrad_dull[9], 1.), label=L"\text{oscillatory}")
    
    notify(y_lims); xlims!(1.5, 12.5)

    Legend(g_plast[1, 1],
        [LineElement(linewidth=linewidth, color=(colorgrad[5], 1.)),
         LineElement(linewidth=linewidth, color=(colorgrad_dull[3], 1.)),
         LineElement(linewidth=linewidth, color=(colorgrad_dull[11], 1.)),
         LineElement(linewidth=linewidth, color=(colorgrad_dull[9], 1.))],
        [L"\text{conventional}", L"\text{monotonic}", L"\text{critical}", L"\text{oscillatory}"],
        orientation=:horizontal,
        labelsize=legendlabelsize*.9,
        patchsize=(linewidth*8, linewidth*8),
        nbanks=2, valign=-2,
        colgap=20, halign=1,
        padding=(20, 20, 20, 20),
        tellheight=false,
        tellwidth=false
    )
    rowsize!(g_plast, 3, Relative(0.65))

    # Bring the whole grid upwards
    rowgap!(g_plast, 1, Relative(-0.06))

    ###############################################
    ### 2.f. Model comparisson: Brief stimulation
    ###############################################
    data = joinpath(datadir(), "paper", "numeric_stimulation_brief")

    ###########################################################################
    # --- Load model data ---
    data_folder = joinpath(data, "monotonic")
    sim_names = readdir(data_folder)
    data_mono = wload(datadir(data_folder, sim_names[1]))

    data_folder = joinpath(data, "critical")
    sim_names = readdir(data_folder)
    data_crit = wload(datadir(data_folder, sim_names[1]))

    data_folder = joinpath(data, "oscillatory")
    sim_names = readdir(data_folder)
    data_osc = wload(datadir(data_folder, sim_names[1]))

    data_folder = joinpath(data, "conventional")
    sim_names = readdir(data_folder)
    data_conv = wload(datadir(data_folder, sim_names[1]))

    # Some parameters
    T = round(Int, 100_000)  # Corresponds to 100 seconds
    bin_size = 500  # ms
    
    # Binned rates
    bin_trace_crit = binRates(data_crit["results/times"], 0.:T; binsize=bin_size);
    bin_trace_mono = binRates(data_mono["results/times"], 0.:T; binsize=bin_size);
    bin_trace_osc = binRates(data_osc["results/times"], 0.:T; binsize=bin_size);
    bin_trace_conv = binRates(data_conv["results/times"], 0.:T; binsize=bin_size);
    x_bins = range(0, 100, length=length(bin_trace_crit))

    ax_brief_stim = Axis(g_brief[1, 2], limits=(47.7, 63., 0., 18))
    vspan!(ax_brief_stim, 50., 55., ymin=0., ymax=.1, color=(colorgrad[7], .85))
    text!(ax_brief_stim, 52.5, 15., text=L"\text{stimulus}", fontsize=textsize*.9, color=:gray20, align=(:center, :top))
    hidedecorations!(ax_brief_stim, grid=true, ticks=true, ticklabels=true, label=true)
    hidespines!(ax_brief_stim)

    ax_brief_conv = Axis(g_brief[2, 2],
                    xticklabelsize=ticklabelsize, yticklabelsize=ticklabelsize,
                    yticks=([3, 15], [L"\textbf{3}", L"15"]),
                    limits=(47.7, 63., 0.01, 25.))
    #
    vspan!(ax_brief_conv, 50., 55., ymin=0., ymax=1., color=(:lightgoldenrod3, .15))
    lines!(ax_brief_conv, x_bins, bin_trace_conv, linewidth=linewidth, color=(:ivory4, 1.), label=L"\text{normalization}")
    hlines!(ax_brief_conv, 3, linestyle=:dash, linewidth=linewidth, color=(:gray, 1.))
    
    ax_brief_mono = Axis(g_brief[3, 2],
                    xticklabelsize=ticklabelsize, yticklabelsize=ticklabelsize,
                    yticks=([3, 15], [L"\textbf{3}", L"15"]),
                    limits=(47.7, 63., 0.01, 25.))
    #
    vspan!(ax_brief_mono, 50., 55., ymin=0., ymax=1., color=(:lightgoldenrod3, .15))
    lines!(ax_brief_mono, x_bins, bin_trace_mono, linewidth=linewidth, color=(colorgrad_dull[3], 1.), label=L"\text{monotonic}")
    hlines!(ax_brief_mono, 3, linestyle=:dash, linewidth=linewidth, color=(:gray, 1.))
    
    ax_brief_crit = Axis(g_brief[4, 2],
                    xticklabelsize=ticklabelsize, yticklabelsize=ticklabelsize,
                    yticks=([3, 15], [L"\textbf{3}", L"15"]),
                    limits=(47.7, 63., 0.01, 25.))
    #
    vspan!(ax_brief_crit, 50., 55., ymin=0., ymax=1., color=(:lightgoldenrod3, .15))
    lines!(ax_brief_crit, x_bins, bin_trace_crit, linewidth=linewidth, color=(colorgrad_dull[11], 1.), label=L"\text{critical}")
    hlines!(ax_brief_crit, 3, linestyle=:dash, linewidth=linewidth, color=(:gray, 1.))
    
    ax_brief_osc = Axis(g_brief[5, 2], xlabel=L"\text{simulation time (s)}", xlabelsize=labelsize,
                    xticklabelsize=ticklabelsize, yticklabelsize=ticklabelsize,
                    xticks=([50, 55, 60], [L"0", L"5", L"10"]),
                    yticks=([3, 15], [L"\textbf{3}", L"15"]),
                    limits=(47.7, 63., 0.01, 24.))
    #
    vspan!(ax_brief_osc, 50., 55., ymin=0., ymax=1., color=(:lightgoldenrod3, .15))
    lines!(ax_brief_osc, x_bins, bin_trace_osc, linewidth=linewidth, color=(colorgrad_dull[9], 1.), label=L"\text{oscillatory}")
    hlines!(ax_brief_osc, 3, linestyle=:dash, linewidth=linewidth, color=(:gray, 1.))
    
    linkxaxes!(ax_brief_osc, ax_brief_mono, ax_brief_crit, ax_brief_conv, ax_brief_stim)
    hidexdecorations!(ax_brief_mono, grid=false, ticks=true, label=true, ticklabels=true)
    hidexdecorations!(ax_brief_crit, grid=false, ticks=true, label=true, ticklabels=true)
    hidexdecorations!(ax_brief_conv, grid=false, ticks=true, label=true, ticklabels=true)
    
    Label(g_brief[1:5, 1], text=L"\text{firing rate (Hz)}", fontsize=labelsize, 
            rotation=pi/2, padding=(0, 150, 5, 0))
    #
    colsize!(g_brief, 1, Relative(0.001))
    rowsize!(g_brief, 1, Relative(0.07))
    colgap!(g_brief, 1, Relative(-0.01))

    Legend(g_brief[6, 2],
        [LineElement(linewidth=linewidth, color=(:ivory4, 1.)),
         LineElement(linewidth=linewidth, color=(colorgrad_dull[3], 1.)),
         LineElement(linewidth=linewidth, color=(colorgrad_dull[11], 1.)),
         LineElement(linewidth=linewidth, color=(colorgrad_dull[9], 1.))],
        [L"\text{normalization}", L"\text{monotonic}", L"\text{critical}", L"\text{oscillatory}"],
        orientation=:horizontal,
        labelsize=legendlabelsize,
        patchsize=(linewidth*8, linewidth*8),
        nbanks=2, valign=-2,
        halign=:right,
        colgap=30, rowgap=30,
        padding=(20, 20, 20, 20),
        tellheight=false,
        tellwidth=false
    )
    rowgap!(g_brief, 5, Relative(-0.12))
    ###############################################
    ### 2.g. Model comparisson: Sustained stimul.
    ###############################################
    data = joinpath(datadir(), "paper", "numeric_stimulation_sustained")

    ###########################################################################
    # --- Load model data ---
    data_folder = joinpath(data, "monotonic")
    sim_names = readdir(data_folder)
    data_mono = wload(datadir(data_folder, sim_names[1]))

    data_folder = joinpath(data, "critical")
    sim_names = readdir(data_folder)
    data_crit = wload(datadir(data_folder, sim_names[1]))

    data_folder = joinpath(data, "oscillatory")
    sim_names = readdir(data_folder)
    data_osc = wload(datadir(data_folder, sim_names[1]))

    data_folder = joinpath(data, "conventional")
    sim_names = readdir(data_folder)
    data_conv = wload(datadir(data_folder, sim_names[1]))

    # Some parameters
    T = round(Int, 7.56e7)  # Corresponds to 21 hours
    bin_size = 180_000  # ms
    
    # Binned rates
    bin_trace_crit = binRates(data_crit["results/times"], 0.:T; binsize=bin_size);
    bin_trace_mono = binRates(data_mono["results/times"], 0.:T; binsize=bin_size);
    bin_trace_osc = binRates(data_osc["results/times"], 0.:T; binsize=bin_size);
    bin_trace_conv = binRates(data_conv["results/times"], 0.:T; binsize=bin_size);
    x_bins = range(0, 21, length=length(bin_trace_crit))

    ax_sust_stim = Axis(g_sust[1, 1], limits=(1.25, 12.5, 0., 23))
    vspan!(ax_sust_stim, 2.77, 20., ymin=0., ymax=.12, color=(colorgrad[7], .85))
    text!(ax_sust_stim, 7.25, 20., text=L"\text{stimulus}", fontsize=textsize*.9, color=:gray20, align=(:center, :top))
    hidedecorations!(ax_sust_stim, grid=true, ticks=true, ticklabels=true, label=true)
    hidespines!(ax_sust_stim)

    ax_sust = Axis(g_sust[2, 1], xlabel=L"\text{simulation time (h)}", xlabelsize=labelsize,
                    ylabel=L"\text{firing rate (Hz)}", ylabelsize=labelsize,
                    xticklabelsize=ticklabelsize, yticklabelsize=ticklabelsize,
                    xticks=([2.77, 5.77, 8.77, 11.77], [L"0", L"3", L"6", L"9"]),
                    yticks=([3, 8, 13, 18], [L"\textbf{3}", L"8", L"13", L"18"]),
                    limits=(1.25, 12.5, 0.1, 16.9))
    #
    vspan!(ax_sust, 2.77, 20., ymin=0., ymax=1., color=(:lightgoldenrod3, .15))
    lines!(ax_sust, x_bins, bin_trace_conv, linewidth=linewidth, color=(:ivory4, 1.), label=L"\text{normalization}")
    lines!(ax_sust, x_bins, bin_trace_mono, linewidth=linewidth, color=(colorgrad_dull[3], 1.), label=L"\text{monotonic}")
    lines!(ax_sust, x_bins, bin_trace_crit, linewidth=linewidth, color=(colorgrad_dull[11], 1.), label=L"\text{critical}")
    lines!(ax_sust, x_bins, bin_trace_osc, linewidth=linewidth, color=(colorgrad_dull[9], 1.), label=L"\text{oscillatory}")
    hlines!(ax_sust, 3, linestyle=:dash, linewidth=linewidth, color=(:gray, 1.))

    linkxaxes!(ax_sust_stim, ax_sust)
    hidexdecorations!(ax_sust_stim, grid=false, ticks=true, label=true, ticklabels=true)
    rowsize!(g_sust, 1, Relative(0.15))
    rowsize!(g_sust, 2, Relative(0.8))
    ###########################################################################
    # Add subplot labels
    Label(g_repl[1, 1, TopLeft()], L"\textbf{a}",
            fontsize=subplotlabelsize,
            font=:bold,
            padding=(0, 150, 5, 0),
            halign=:right)
    #
    Label(g_coll[1, 1, TopLeft()], L"\textbf{b}",
            fontsize=subplotlabelsize,
            font=:bold,
            padding=(0, 150, 5, 0),
            halign=:right)
    #
    Label(g_error[1, 1, TopLeft()], L"\textbf{c}",
            fontsize=subplotlabelsize,
            font=:bold,
            padding=(0, 150, 5, 0),
            halign=:right)
    #
    Label(g_meta[1, 1, TopLeft()], L"\textbf{d}",
            fontsize=subplotlabelsize,
            font=:bold,
            padding=(0, 150, 5, 0),
            halign=:right)
    #
    Label(g_plast[1, 1, TopLeft()], L"\textbf{e}",
            fontsize=subplotlabelsize,
            font=:bold,
            padding=(0, 150, 5, 0),
            halign=:right)
    #
    Label(g_brief[1, 1, TopLeft()], L"\textbf{f}",
            fontsize=subplotlabelsize,
            font=:bold,
            padding=(0, 150, 5, 0),
            halign=:right)
    #
    Label(g_sust[1, 1, TopLeft()], L"\textbf{g}",
            fontsize=subplotlabelsize,
            font=:bold,
            padding=(0, 150, 5, 0),
            halign=:right)
    #
    rowgap!(fig.layout, 5, Relative(0.02))
    colgap!(fig.layout, 8, Relative(0.05))
    colgap!(fig.layout, 15, Relative(0.03))

    (!isdir(save_path)) && (mkpath(save_path))
    save(joinpath(save_path, string("figure_2.png")), fig)
    # img = GLMakie.colorbuffer(fig.scene)
    # save(joinpath(save_path, string("figure_2.tiff")), img)
end

####################################################################
####################################################################
####################################################################
# ___________ --- Figure 3 - Compartmentalisation --- ____________ #
####################################################################
####################################################################
####################################################################
function makeFigure3()
    fig = Figure(size=(4000, 3000), figure_padding=60)
    
    g_legend = fig[1:2, 1:4] = GridLayout()
    g_ecdf = fig[1:2, 5:15] = GridLayout()

    g_stats = fig[3:4, 1:7] = GridLayout()
    g_wass = fig[3:4, 8:15] = GridLayout()

    g_lesion = fig[5:7, 1:7] = GridLayout()
    g_controls = fig[5:7, 8:10] = GridLayout()
    g_legend2 = fig[5:7, 11:15] = GridLayout()
    
    # Define overall style parameters
    labelsize = 70
    ticklabelsize = 58
    legendlabelsize = 58
    textsize = 70
    subplotlabelsize = 70
    colorbarsize = 40
    markersize = 35
    linewidth = 6

    ###############################################
    ### 3.a. Compartments: ECDFs
    ###############################################
    data = joinpath(datadir(), "paper", "numeric_compartment_data")

    ###########################################################################
    # --- Load model data ---
    data_folder = joinpath(data, "withlow")
    sim_names = readdir(data_folder)
    data_w = wload(datadir(data_folder, sim_names[1]))  # with low

    data_folder = joinpath(datadir(), "paper", "numeric_compartments_withlow")
    sim_names = readdir(data_folder)
    data_w_full = wload(datadir(data_folder, sim_names[end]))  # with low

    # --- Load model data ---
    data_folder = joinpath(data, "onlylow")
    sim_names = readdir(data_folder)
    data_wo = wload(datadir(data_folder, sim_names[1])) # without low

    data_folder = joinpath(datadir(), "paper", "numeric_compartments_onlylow")
    sim_names = readdir(data_folder)
    data_wo_full = wload(datadir(data_folder, sim_names[end]))  # without low

    # Discrete gradients of length 23
    comps = data_w["data/comps"]
    w_color = cgrad(:coolwarm, 2*length(comps), categorical=true)[24:end]
    wo_color = cgrad(:coolwarm,  2*length(comps), categorical=true, rev=true)[24:end]

    ecdf_w = data_w["data/ecdfs"]
    ecdf_wo = data_wo["data/ecdfs"]

    trace_w = data_w["data/traces"]
    trace_wo = data_wo["data/traces"]

    # Experimental distribution
    μ_exp = 1.8
    σ2_exp = 0.0877
    mu_data_w = mean(data_w_full["results/weights"][1:1000])
    mu_data_wo = mean(data_wo_full["results/weights"][1:1000])

    μ_x = exp(μ_exp + σ2_exp/2)    # mean in log space
    w_vals = rand(LogNormal(μ_exp + log(mu_data_w / μ_x), sqrt(σ2_exp)), 1_000_000)
    wo_vals = rand(LogNormal(μ_exp + log(mu_data_wo / μ_x), sqrt(σ2_exp)), 1_000_000)

    Nsim = size(trace_w, 2)
    x_bins = range(0, 50_000., length=1000)

    ax_ecdf_w = Axis(g_ecdf[1, 1], xlabel=L"\text{synaptic size (a.u.)}", xlabelsize=labelsize,
            ylabel=L"\text{cumulative dist.}", ylabelsize=labelsize,
            xticklabelsize=ticklabelsize, yticklabelsize=ticklabelsize, ylabelpadding=30,
            xticks=([1e-7, 1e-5, 1e-3, 1e-1, 1], [L"10^{-7}", L"10^{-5}", L"10^{-3}", L"10^{-1}", L"10^{0}"]),
            yticks=([0., .5, 1.], [L"0", L"0.5", L"1"]),
            limits=(0.99e-8, .8, -0.01, 1.01),
            xscale=log10)
    #
    for c in 1:length(comps)
        ecdfplot!(ax_ecdf_w, ecdf_w[:, c], color=w_color[c], linewidth=linewidth, label=L"\text{w/}")
    end
    ecdfplot!(ax_ecdf_w, w_vals, color=(:green3, 1.), linewidth=linewidth*1.2)
    ax_trace_w = Axis(g_ecdf[1, 1],
            halign=0.22, valign=0.85, width=Relative(0.45), height=Relative(0.5),
            xticklabelsize=ticklabelsize*.9, yticklabelsize=ticklabelsize*.9,
            xlabel=L"\text{sim. time (h)}", xlabelsize=labelsize*.9,
            ylabel=L"\text{activity (Hz)}", ylabelsize=labelsize*.9,
            xticks=([5_000., 8_600., 12_200., 15_800., 19_400.], [L"0", L"1", L"2", L"3", L"4"]),
            yticks=([3., 40., 80.], [L"\textbf{3}", L"40", L"80"]),
            limits=(3_000, 22_000, 0., 94.))
    #
    vspan!(ax_trace_w, -1., 5_000., ymin=0., ymax=1., color=(:gray, .15))
    text!(ax_trace_w, 5_100., 15., text=L"\text{no STDP}", rotation=.5*π, fontsize=textsize*.8, color=:gray20)
    for sim in 1:Nsim
        lines!(ax_trace_w, x_bins, trace_w[:, sim], color=w_color[sim], linewidth=linewidth)
    end
    hlines!(ax_trace_w, 3, linestyle=:dash, linewidth=linewidth, color=(:gray, 1.))
    ax_ecdf_wo = Axis(g_ecdf[1, 2], xlabel=L"\text{synaptic size (a.u.)}", xlabelsize=labelsize,
            xticklabelsize=ticklabelsize, yticklabelsize=ticklabelsize,
            xticks=([1e-7, 1e-5, 1e-3, 1e-1, 1], [L"10^{-7}", L"10^{-5}", L"10^{-3}", L"10^{-1}", L"10^{0}"]),
            limits=(0.99e-8, .8, -0.01, 1.01),
            xscale=log10)
    #
    for c in 1:length(comps)
        ecdfplot!(ax_ecdf_wo, ecdf_wo[:, c], color=wo_color[c], linewidth=linewidth, label=L"\text{w/o}")
    end    
    ecdfplot!(ax_ecdf_wo, wo_vals, color=(:green3, 1.), linewidth=linewidth*1.2)    
    ax_trace_wo = Axis(g_ecdf[1, 2], 
            halign=0.22, valign=0.85, width=Relative(0.45), height=Relative(0.5),
            xlabel=L"\text{sim. time (h)}", xlabelsize=labelsize*.9,
            ylabel=L"\text{activity (Hz)}", ylabelsize=labelsize*.9,
            xticklabelsize=ticklabelsize*.9, yticklabelsize=ticklabelsize*.9,
            xticks=([5_000., 8_600., 12_200., 15_800., 19_400.], [L"0", L"1", L"2", L"3", L"4"]),
            yticks=([3., 30., 60.], [L"\textbf{3}", L"30", L"60"]),
            limits=(3_000, 22_000, 0., 74.))
    #
    vspan!(ax_trace_wo, -1., 5_000., ymin=0., ymax=1., color=(:gray, .15))
    text!(ax_trace_wo, 5_100., 12., text=L"\text{no STDP}", rotation=.5*π, fontsize=textsize*.8, color=:gray20)
    for sim in 1:Nsim
        lines!(ax_trace_wo, x_bins, trace_wo[:, sim], color=wo_color[sim], linewidth=linewidth)
    end
    hlines!(ax_trace_wo, 3, linestyle=:dash, linewidth=linewidth, color=(:gray, 1.))

    linkyaxes!(ax_ecdf_w, ax_ecdf_wo)
    hideydecorations!(ax_ecdf_wo, grid=false, ticks=false, label=true, ticklabels=true)

    ###############################################
    ### 3.c. Compartments: Mean and variance
    ###############################################
    means_w = data_w["data/means"]
    means_wo = data_wo["data/means"]

    vars_w = data_w["data/vars"]
    vars_wo = data_wo["data/vars"]

    x_vals = copy(comps)


    ax_means = Axis(g_stats[2, 1], xlabel=L"\text{# compartments}", xlabelsize=labelsize,
            ylabel=L"\mu \times 10^{-2} \text{ (a.u.)}", ylabelsize=labelsize,  ylabelpadding=30,
            xticklabelsize=ticklabelsize, yticklabelsize=ticklabelsize, aspect=AxisAspect(2.3),
            xticks=([1, 50, 100, 150, 200], [L"1", L"50", L"100", L"150", L"200"]),
            yticks=([0.02, .025, .03], [L"2", L"2.5", L"3"]),
            limits=(.5, 200.5, 0.015, 0.035))
    #
    lines!(ax_means, x_vals, means_w, color=(w_color[end], .9), linewidth=linewidth, label=L"\text{w/}")
    lines!(ax_means, x_vals, means_wo, color=(wo_color[end], .9), linewidth=linewidth, label=L"\text{w/o}")
    ax_vars = Axis(g_stats[2, 1],
            yaxisposition=:right, aspect=AxisAspect(2.3),  ylabelpadding=30,
            ylabel=L"\sigma \times 10^{-2} \text{ (a.u.)}", ylabelsize=labelsize,
            xticklabelsize=ticklabelsize, yticklabelsize=ticklabelsize,
            yticks=([0.02, .025, .03], [L"2", L"2.5", L"3"]),
            limits=(.5, 200.5, 0.015, 0.035))
    #
    lines!(ax_vars, x_vals, sqrt.(vars_w), color=(w_color[end], .9), linewidth=linewidth, linestyle=:dot, label=L"\text{w/}")
    lines!(ax_vars, x_vals, sqrt.(vars_wo), color=(wo_color[end], .9), linewidth=linewidth, linestyle=:dot, label=L"\text{w/o}")
    linkxaxes!(ax_means, ax_vars)
    hidexdecorations!(ax_vars, grid=false, ticks=false, label=true, ticklabels=true)
    Legend(g_stats[1, 1],
        [LineElement(linewidth=linewidth, color=(:ivory4, 1.)),
         LineElement(linewidth=linewidth, linestyle=:dot, color=(:ivory4, 1.))],
        [L"μ", L"σ"],
        orientation=:horizontal,
        labelsize=legendlabelsize,
        patchsize=(linewidth*8, linewidth*8),
        nbanks=1, valign=1.5,
        halign=.15,
        colgap=30, rowgap=30,
        padding=(20, 20, 20, 20),
        tellheight=false,
        tellwidth=false
    )
    rowsize!(g_stats, 1, Relative(0.05))
    rowgap!(g_stats, 1, Relative(-0.05))
    ###############################################
    ### 3.d. Compartments: Wasserstein
    ###############################################
    w1_w = data_w["data/wasserstein-1"]
    w2_w = data_w["data/wasserstein-2"]

    w1_wo = data_wo["data/wasserstein-1"]
    w2_wo = data_wo["data/wasserstein-2"]

    ax_wass = Axis(g_wass[2, 1], xlabel=L"\text{# compartments}", xlabelsize=labelsize, ylabelpadding=30,
            ylabel=L"\text{cdf distance} \times 10^{-3} \text{(a.u.)}", ylabelsize=labelsize,
            xticklabelsize=ticklabelsize, yticklabelsize=ticklabelsize, aspect=AxisAspect(2.3),
            xticks=([1, 50, 100, 150, 200], [L"1", L"50", L"100", L"150", L"200"]),
            yticks=([.005, .01, .015], [L"5", L"10", L"15"]),
            limits=(.5, 200.5, 0.001, 0.018))
    #
    lines!(ax_wass, x_vals, w1_w, color=(w_color[end], .9), linewidth=linewidth, label=L"\text{w/}")
    lines!(ax_wass, x_vals, w1_wo, color=(wo_color[end], .9), linewidth=linewidth, label=L"\text{w/o}")
    lines!(ax_wass, x_vals, w2_w, color=(w_color[end], .9), linewidth=linewidth, linestyle=:dash, label=L"\text{w/}")
    lines!(ax_wass, x_vals, w2_wo, color=(wo_color[end], .9), linewidth=linewidth, linestyle=:dash, label=L"\text{w/o}")
    Legend(g_wass[1, 1],
        [LineElement(linewidth=linewidth, color=(:ivory4, 1.)),
         LineElement(linewidth=linewidth, linestyle=:dash, color=(:ivory4, 1.))],
        [L"W1", L"W2"],
        orientation=:horizontal,
        labelsize=legendlabelsize,
        patchsize=(linewidth*8, linewidth*8),
        nbanks=1, valign=1.5,
        halign=.18,
        colgap=30, rowgap=30,
        padding=(20, 20, 20, 20),
        tellheight=false,
        tellwidth=false
    )
    rowsize!(g_wass, 1, Relative(0.05))
    rowgap!(g_wass, 1, Relative(-0.05))

    ###############################################
    ### 3.d. Compartments: Lesion
    ###############################################
    data = joinpath(datadir(), "paper", "numeric_lesion")

    ###########################################################################
    # --- Load model data ---
    data_folder = joinpath(data, "prune_100")
    sim_names = readdir(data_folder)
    data_les = wload(datadir(data_folder, sim_names[1]))

    # Prune with 100 compartments
    oml_pre_les = data_les["trackers/weights"][1:330, 500];
    iml_pre_les = data_les["trackers/weights"][331:660, 500];
    dg_pre_les = data_les["trackers/weights"][661:1000, 500];

    oml_post_les = filter(i->i>0, data_les["trackers/weights"][1:330, end]);
    iml_post_les = data_les["trackers/weights"][331:660, end];
    dg_post_les = data_les["trackers/weights"][661:1000, end];

    data_pre_les = vcat(oml_pre_les, iml_pre_les, dg_pre_les);
    data_post_les = vcat(oml_post_les, iml_post_les, dg_post_les);


    # Violin/box plot
    p_oml_les = pvalue(MannWhitneyUTest(oml_pre_les, oml_post_les))
    p_iml_les = pvalue(MannWhitneyUTest(iml_pre_les, iml_post_les))
    p_dg_les = pvalue(MannWhitneyUTest(dg_pre_les, dg_post_les))

    @info p_oml_les, p_iml_les, p_dg_les

    ax_les_les = Axis(g_lesion[1, 1], 
            ylabel=L"\text{synaptic size (a.u.)}", ylabelsize=labelsize, ylabelpadding=30,
            xticklabelsize=ticklabelsize, yticklabelsize=ticklabelsize,
            xticks=([1, 2, 3], [L"\text{OML}", L"\text{IML}", L"\text{DG}"]),
            yticks=([0., .05, .1, .15], [L"0", L"0.05", L"0.1", L"0.15"]),
            limits=(0.5, 3.5, -0.015, 0.19,))
    #
    violin!(ax_les_les, vcat(0.8 * ones(length(oml_pre_les)), 1.8*ones(length(iml_pre_les)), 2.8*ones(length(dg_pre_les))), data_pre_les, color=(colorgrad[4], 0.5), width=0.5)
    violin!(ax_les_les, vcat(1.2 * ones(length(oml_post_les)), 2.2*ones(length(iml_post_les)), 3.2*ones(length(dg_post_les))), data_post_les, color=(colorgrad[2], 0.5), width=0.5)
    boxplot!(ax_les_les, vcat(0.8 * ones(length(oml_pre_les)), 1.8*ones(length(iml_pre_les)), 2.8*ones(length(dg_pre_les))), data_pre_les, color=colorgrad[4], whiskerlinewidth=linewidth*.7, medianlinewidth=linewidth*.7, width=0.25, label=L"\text{pre-lesion}")
    boxplot!(ax_les_les, vcat(1.2 * ones(length(oml_post_les)), 2.2*ones(length(iml_post_les)), 3.2*ones(length(dg_post_les))), data_post_les, color=colorgrad[2], whiskerlinewidth=linewidth*.7, medianlinewidth=linewidth*.7, width=0.25, label=L"\text{post-lesion}")
    # Make lines with significance above the violins
    hlines!(ax_les_les, [.14, .14, .14], xmin=[0.11, .44, .769], xmax=[.222, .555, .89], color=:black, linewidth=linewidth*.65)
    text!(ax_les_les, [1, 2, 3], [.14, .145, 0.145], text=[plot_p(p_oml_les), plot_p(p_iml_les), plot_p(p_dg_les)], align=(:center, :bottom), color=:black, fontsize=textsize*.8)
    axislegend(ax_les_les, position=(.99, .99), colgap=40, labelsize=legendlabelsize, patchsize=(linewidth*10, linewidth*10), merge=true, nbanks=2)

    ###############################################
    ### 3.e. Compartments: Lesion - controls
    ###############################################
    # --- Load model data ---
    data_folder = joinpath(data, "control")
    sim_names = readdir(data_folder)
    data_ctr = wload(datadir(data_folder, sim_names[1]))

    data_folder = joinpath(data, "prune_1")
    sim_names = readdir(data_folder)
    data_one = wload(datadir(data_folder, sim_names[1]))

    # No pruning
    oml_pre_ctr_mu = mean(data_ctr["trackers/weights"][1:330, 500]);
    iml_pre_ctr_mu = mean(data_ctr["trackers/weights"][331:660, 500]);
    dg_pre_ctr_mu = mean(data_ctr["trackers/weights"][661:1000, 500]);

    oml_post_ctr_mu = mean(filter(i->i>0, data_ctr["trackers/weights"][1:330, end]));
    iml_post_ctr_mu = mean(data_ctr["trackers/weights"][331:660, end]);
    dg_post_ctr_mu = mean(data_ctr["trackers/weights"][661:1000, end]);

    # Prune with 1 compartment
    oml_pre_one_mu = mean(data_one["trackers/weights"][1:333, 500]);
    iml_pre_one_mu = mean(data_one["trackers/weights"][334:666, 500]);
    dg_pre_one_mu = mean(data_one["trackers/weights"][667:1000, 500]);

    oml_post_one_mu = mean(filter(i->i>0, data_one["trackers/weights"][1:333, end]));
    iml_post_one_mu = mean(data_one["trackers/weights"][334:666, end]);
    dg_post_one_mu = mean(data_one["trackers/weights"][667:1000, end]);

    # Prepare data
    plot_data_ctr = [oml_pre_ctr_mu oml_post_ctr_mu;
                     iml_pre_ctr_mu iml_post_ctr_mu;
                     dg_pre_ctr_mu dg_post_ctr_mu]
    #
    plot_data_one = [oml_pre_one_mu oml_post_one_mu;
                     iml_pre_one_mu iml_post_one_mu;
                     dg_pre_one_mu dg_post_one_mu]
    #
    colors = [colorgrad[5], colorgrad[9]]       # [control, one]
    markers = [:circle, :rect, :utriangle]      # [OML, IML, DG]
    
    ax_ctr_one = Axis(g_controls[1, 1], aspect=AxisAspect(.8), xlabel=L"\text{time relative to lesion}", xlabelsize=labelsize,
            ylabel=L"\text{mean size} \times 10^{-2} \text{ (a.u.)}", ylabelsize=labelsize,
            xticklabelsize=labelsize, yticklabelsize=ticklabelsize,
            xticks=([1, 2], [L"\text{pre}", L"\text{post}"]), ylabelpadding=40,
            yticks=([0, .01, .02, .03], [L"0", L"1", L"2", L"3"]),
            limits=(0.7, 2.3, -.007, .031))
    #
    for cat in 1:3
        lines!(ax_ctr_one, [1, 2], plot_data_one[cat, :], color=colors[2], linewidth=linewidth)
        scatter!(ax_ctr_one, [1, 2], plot_data_one[cat, :], color=colors[2], marker=markers[cat], markersize=markersize*2.)
    end
    
    ax_ctr = Axis(g_controls[1, 1], yaxisposition=:right, aspect=AxisAspect(.8),
            ylabel=L"\text{mean size} \times 26 \times 10^{-3} \text{ (a.u.)}", ylabelsize=labelsize,
            xticklabelsize=labelsize, yticklabelsize=ticklabelsize,
            xticks=([1, 2], [L"\text{pre}", L"\text{post}"]), ylabelpadding=40,
            yticks=([.02644, .02650, .02656, .02662], [L"44", L"50", L"56", L"62"]),
            limits=(0.7, 2.3, .026399, .026626))
    #
    for cat in 1:3
        yvals = plot_data_ctr[cat, :]
        lines!(ax_ctr, [1, 2], yvals, color=colors[1], linewidth=linewidth)
        scatter!(ax_ctr, [1, 2], yvals, color=colors[1], marker=markers[cat], markersize=markersize*2.)
    end
    linkxaxes!(ax_ctr, ax_ctr_one)
    hidexdecorations!(ax_ctr, grid=false, ticks=false, label=true, ticklabels=true)
    hideydecorations!(ax_ctr, grid=true, ticks=false, label=false, ticklabels=false)

    ###############################################
    ### 3.a. Legend
    ###############################################
    labels_leg = [L"%$(x)" for x in x_vals]
    minorcbticks = collect(range(0, 1, length=length(x_vals)))
    tick_indices = [1, 5, 10, 14, 19, 23]
    Colorbar(g_legend[2, 1],
        colormap=w_color,
        minorticks=minorcbticks, minorticksvisible=true,
        ticks=(minorcbticks[tick_indices], labels_leg[tick_indices]),
        ticklabelsize=ticklabelsize,
        label=L"\textbf{w/ upper bound}", labelsize=labelsize,
        vertical=false, size=colorbarsize,
        tellwidth=false, tellheight=false, width=Relative(.8)
    )
    Colorbar(g_legend[3, 1],
        colormap=wo_color,
        minorticks=minorcbticks, minorticksvisible=true,
        ticks=(minorcbticks[tick_indices], labels_leg[tick_indices]),
        ticklabelsize=ticklabelsize,
        label=L"\textbf{w/o upper bound}", labelsize=labelsize,
        vertical=false, size=colorbarsize,
        tellwidth=false, tellheight=false, width=Relative(.8)
    )
    Label(g_legend[4, 1], text=L"\text{# of compartments}", fontsize=labelsize, tellwidth=false, tellheight=false)
    rowgap!(g_legend, 2, Relative(0.1))

    ###############################################
    ### 3.e. Legend
    ###############################################
    color_elem = [MarkerElement(marker=:circle, color=(colorgrad[5], 1), strokecolor=:transparent, markersize=markersize*2.),
                  MarkerElement(marker=:circle, color=(colorgrad[9], 1), strokecolor=:transparent, markersize=markersize*2.)]
    #
    shape_elem = [MarkerElement(marker=:circle, color=(:gray20, 1), strokecolor=:transparent, markersize=markersize*2.),
                  MarkerElement(marker=:rect, color=(:gray20, 1), strokecolor=:transparent, markersize=markersize*2.),
                  MarkerElement(marker=:utriangle, color=(:gray20, 1), strokecolor=:transparent, markersize=markersize*2.)]
    #
    Legend(g_legend2[1, 1],
        [color_elem],
        [[L"\text{no pruning}", L"\text{sinlge compartment}"]],
        [L"\textbf{control case}"],
        orientation=:vertical,
        labelsize=legendlabelsize,
        titleposition=:top, titlesize=labelsize, titlevalign=:top,
        patchsize=(linewidth*8, linewidth*8),
        nbanks=1, framevisible=false,
        # valign=1.5, halign=.15,
        colgap=30, rowgap=30,
        groupgap=50,
        padding=(20, 20, 20, 20),
        tellheight=false,
        tellwidth=false
    )
    Legend(g_legend2[2, 1],
        [shape_elem],
        [[L"\text{ OML}", L"\text{ IML}", L"\text{ DG}"]],
        [L"\textbf{layer}"],
        orientation=:vertical,
        labelsize=legendlabelsize,
        titleposition=:top, titlesize=labelsize, titlevalign=1.,
        patchsize=(linewidth*8, linewidth*8),
        nbanks=3, framevisible=false,
        colgap=40, rowgap=30,
        groupgap=50,
        padding=(20, 20, 20, 20),
        tellheight=false,
        tellwidth=false
    )
    rowgap!(g_legend2, 1, Relative(-0.1))

    ###########################################################################
    # Add subplot labels
    Label(g_legend[1, 1, TopLeft()], L"\textbf{a}",
        fontsize=subplotlabelsize,
        font=:bold,
        padding=(0, 150, 5, 0),
        halign=:right)
    #
    Label(g_stats[1, 1, TopLeft()], L"\textbf{b}",
        fontsize=subplotlabelsize,
        font=:bold,
        padding=(0, 150, 5, 0),
        halign=:right)
    #
    Label(g_wass[1, 1, TopLeft()], L"\textbf{c}",
        fontsize=subplotlabelsize,
        font=:bold,
        padding=(0, 150, 5, 0),
        halign=:right)
    #
    Label(g_lesion[1, 1, TopLeft()], L"\textbf{d}",
        fontsize=subplotlabelsize,
        font=:bold,
        padding=(0, 150, 5, 0),
        halign=:right)
    #
    Label(g_controls[1, 1, TopLeft()], L"\textbf{e}",
        fontsize=subplotlabelsize,
        font=:bold,
        padding=(0, 150, 5, 0),
        halign=:right)
    #

    # Row gaps
    rowgap!(fig.layout, 2, Relative(0.02))
    rowgap!(fig.layout, 4, Relative(0.05))
    # Column gaps
    colgap!(fig.layout, 4, Relative(0.05))

    (!isdir(save_path)) && (mkpath(save_path))
    save(joinpath(save_path, string("figure_3.png")), fig)
    # (!isdir(save_path)) && (mkpath(save_path))
    # img = GLMakie.colorbuffer(fig.scene)
    # save(joinpath(save_path, string("figure_3.tiff")), img)
end



####################################################################
####################################################################
####################################################################
# ___________ --- Figure 2 - Numerical simulations --- ___________ #
####################################################################
####################################################################
####################################################################

function makeSuppl1()
    fig = Figure(size=(1080, 720), figure_padding=50)

    # Define text size parameters
    labelsize = 42
    ticklabelsize = 28
    legendlabelsize = 38

    # Define style parameters
    linewidth = 4

    # Load the normalised log-weight pool from Monte Carlo simulation
    folder_name = "monteCarlo"
    save_folder = datadir("paper", folder_name)
    save_name = "approximation"
    fid = h5open(joinpath(save_folder, save_name), "r")
    lnw_pool = read(fid["data/lnw_pool"])   # ln(w_i): log of normalised weights
    close(fid)

    # --- Fit Normal purely from the data
    # No theoretical parameters: the claim is purely empirical
    emp_mu = mean(lnw_pool)
    emp_std = std(lnw_pool)
    fw = Distributions.Normal(emp_mu, emp_std)
    x = range(emp_mu - 4*emp_std, emp_mu + 4*emp_std, length=300)

    ax = Axis(fig[1, 1],
              xlabel=L"\ln \tilde{w}_i", xlabelsize=labelsize,
              ylabel=L"\text{probability density}", ylabelsize=labelsize,
              xticks=([-11, -9, -7], [L"-11", L"-9", L"-7"]), xticklabelsize=ticklabelsize, 
              yticks=([0., .2, .4, .6], [L"0", L"0.2", L"0.4", L"0.6"]), yticklabelsize=ticklabelsize,
              limits=(-11.7, -5.5, 0, 0.79))
    #
    hist!(ax, lnw_pool, normalization=:pdf, bins=100, color=(:steelblue, 0.4), label=L"\text{empirical } \ln \tilde{w}_i")
    lines!(ax, x, pdf.(fw, x), linewidth=linewidth, color=:red, label=L"\text{fitted } \mathcal{N}(\mu_{\ln \tilde{w}},\, \sigma_{\ln \tilde{w}}^2)")
    axislegend(ax, position=:rt, labelsize=legendlabelsize, framevisible=false, patchsize=(linewidth*8, linewidth*8))

    (!isdir(save_path)) && (mkpath(save_path))
    save(joinpath(save_path, string("supp_fig_1.png")), fig)
    # img = GLMakie.colorbuffer(fig.scene)
    # save(joinpath(save_path, string("supp_fig_1.tiff")), img)
end

function makeSuppl2()
    fig = Figure(size=(1080, 720), figure_padding=50)

    # Define text size parameters
    labelsize = 42
    ticklabelsize = 28
    legendlabelsize = 38

    # Define style parameters
    linewidth = 4

    ###############################################
    ### FW approximation of I_z distribution
    ###############################################
    # --- Load data
    folder_name = "monteCarlo"
    save_folder = datadir("paper", folder_name)
    save_name = "approximation"
    fid = h5open(joinpath(save_folder, save_name), "r")
    dr = read(fid["data/input_drive"])
    close(fid)

    save_name = "approx_statistics"
    fid = h5open(joinpath(save_folder, save_name), "r")
    mu_I = read(fid["data/mu_I"])
    sigma_I = read(fid["data/sigma_I"])
    close(fid)

    fw_dist = LogNormal(mu_I, sigma_I)
    x_vals = range(quantile(dr, 0.001), quantile(dr, 0.999), length=600)

    ax_approx = Axis(fig[1, 1],
                xlabel=L"I = \sum_i x_i \tilde{w}_i", xlabelsize=labelsize,
                ylabel=L"\text{density}", ylabelsize=labelsize,
                xticks=([32, 34, 36, 38], [L"32", L"34", L"36", L"38"]), xticklabelsize=ticklabelsize,
                yticks=([0.1, 0.3, 0.5, 0.7], [L"0.1", L"0.3", L"0.5", L"0.7"]), yticklabelsize=ticklabelsize,
                limits=(31.7, 37.3, 0., 0.8))
    hist!(ax_approx, dr, normalization=:pdf, bins=300, alpha=.8, color=cm50[43], label=L"\text{empirical dist.}")
    lines!(ax_approx, x_vals, pdf.(fw_dist, x_vals); linewidth=linewidth, color=cm50[22], label=L"\text{FW approximation}")
    axislegend(ax_approx, position=:rt, labelsize=legendlabelsize, patchsize=(linewidth*5, linewidth*5), framevisible=false)

    (!isdir(save_path)) && (mkpath(save_path))
    save(joinpath(save_path, string("supp_fig_2.png")), fig)
    # img = GLMakie.colorbuffer(fig.scene)
    # save(joinpath(save_path, string("supp_fig_3.tiff")), img)
end


function makeSuppl3()
    fig = Figure(size=(1080, 720), figure_padding=50)
    
    # Define text size parameters
    labelsize = 42
    ticklabelsize = 28

    # Define style parameters
    markersize = 25
    linewidth = 4

    # --- Load data
    folder_name = "monteCarlo"
    save_folder = datadir("paper", folder_name)
    save_name = "approximation"
    fid = h5open(joinpath(save_folder, save_name), "r")
    lnw_pool = read(fid["data/lnw_pool"])       # log of empirical normalized weights
    close(fid)

    save_name = "approx_statistics"
    fid = h5open(joinpath(save_folder, save_name), "r")
    mu_w = read(fid["data/mu_norm"])     # Effective log mean of normalized weights
    close(fid)

    N_vals  = collect(1:500:5000)
    sigma_w_vals = collect(.5:0.1:2.0)
    n_samples = 10_000
    rng = MersenneTwister(42)

    results = Dict()

    for sigma_w in sigma_w_vals
        stds_empirical = Float64[]
        for N in N_vals
            lnw_pool = Float64[]
            for _ in 1:n_samples
                w̃ = exp.(mu_w .+ sigma_w .* randn(rng, N))
                w  = w̃ ./ sum(w̃)
                append!(lnw_pool, log.(w))
            end
            push!(stds_empirical, std(lnw_pool))
        end
        results[sigma_w] = stds_empirical
    end

    ax = Axis(fig[1, 1], 
            xlabel=L"N", xlabelsize=labelsize,
            ylabel=L"\sigma_{\ln \tilde{w}_i}", ylabelsize=labelsize,
            xticks=([0, 1000, 2000, 3000, 4000, 5000], [L"0", L"1000", L"2000", L"3000", L"4000", L"5000"]), xticklabelsize=ticklabelsize,
            yticks=([0.5, 1., 1.5, 2.], [L"0.5", L"1", L"1.5", L"2"]), yticklabelsize=ticklabelsize,
            limits=(0, 5050, 0.4, 2.1))
    #
    for (k, sigma_w) in enumerate(sigma_w_vals)
        scatter!(ax, N_vals, results[sigma_w]; markersize=markersize, color=cm50[k+5], label=L"\sigma_w = %$(sigma_w)")
        hlines!(ax, [sigma_w]; linestyle=:dash, linewidth=linewidth, color=cm50[k+5], label="")
    end

    (!isdir(save_path)) && (mkpath(save_path))
    save(joinpath(save_path, string("supp_fig_3.png")), fig)
    # img = GLMakie.colorbuffer(fig.scene)
    # save(joinpath(save_path, string("supp_fig_3.tiff")), img)
end

function makeSuppl4()
    fig = Figure(size=(1080, 520), figure_padding=50)
    g_dist = fig[1, 1] = GridLayout()
    
    # Define text size parameters
    labelsize = 42
    ticklabelsize = 28

    # Define style parameters
    linewidth = 4

    ############################################### 
    ### Low synaptic bound: Runaway distr.
    ###############################################
    data = joinpath(datadir(), "paper", "numeric_stdp_homeostasis")

    ###########################################################################
    # --- Load model data ---
    data_folder = joinpath(data, "critical")
    sim_names = readdir(data_folder)
    data_crit = wload(datadir(data_folder, sim_names[1]))
    weights = data_crit["results/weights"][1:1000, end]

    ax_dist_top = Axis(g_dist[1, 1],
                    xticklabelsize=ticklabelsize, yticklabelsize=ticklabelsize,
                    yticks=([650], [L"650"]), limits=(5e-9, 2., 600., 700.))
    #
    ax_dist = Axis(g_dist[2, 1], xlabel=L"\text{synaptic size (a.u.)}", xlabelsize=labelsize,
                    ylabel=L"\text{# of synapses}", ylabelsize=labelsize, ylabelpadding=25,
                    xticklabelsize=ticklabelsize, yticklabelsize=ticklabelsize,
                    xticks=([0., 0.3, 0.6, 0.9, 1.2], [L"0", L"0.3", L"0.6", L"0.9", L"1.2"]),
                    yticks=([0, 10, 20, 30], [L"0", L"10", L"20", L"30"]),
                    limits=(0., 1.45, 0.01, 32.))
    #

    hidexdecorations!(ax_dist_top, grid=false)
    ax_dist_top.bottomspinevisible=false; ax_dist.topspinevisible=false
    linkxaxes!(ax_dist_top, ax_dist); rowgap!(g_dist, 10)
    plt_angle = pi/8; linelength = 30

    segments = lift(
            @lift($(ax_dist_top.yaxis.attributes.endpoints)[1]),
            @lift($(ax_dist.yaxis.attributes.endpoints)[2]),
            @lift($(ax_dist_top.elements[:yoppositeline][1])[1]),
            @lift($(ax_dist.elements[:yoppositeline][1])[2]),
        ) do p1, p2, p3, p4
        ps = Point2f[p1, p2, p3, p4]
        
        map(ps) do p
            a = p + Point2f(cos(plt_angle), sin(plt_angle)) * 0.5 * linelength
            b = p - Point2f(cos(plt_angle), sin(plt_angle)) * 0.5 * linelength
            (a, b)
        end
    end

    linesegments!(fig.scene, segments, color=:black)

    hist!(ax_dist, weights, color=(colorgrad[4], 1.), bins=200, strokewidth=3., strokecolor=(colorgrad[4], 1.))
    arrows!(ax_dist, [Point2f(1.3, 16.)], [Point2f(1.38, 2.) - Point2f(1.3, 16.)],
                    linewidth=linewidth*2., arrowsize=linewidth*7., color=:black, lengthscale=1)
    #
    hist!(ax_dist_top, weights, color=(colorgrad[4], 1.), bins=200, strokewidth=3., strokecolor=(colorgrad[4], 1.))
    ax_dist_inset = Axis(g_dist[2, 1], xlabel=L"\text{syn. size (log10)}", xlabelsize=labelsize*0.8,
                    halign=0.75, valign=1.2, width=Relative(0.4), height=Relative(0.6),
                    ylabel=L"\text{cdf}", ylabelsize=labelsize,
                    xticks=([1e-8, 1e-4, 1.], [L"10^{-8}", L"10^{-4}", L"10^0"]),
                    yticks=([0., 0.5, 1.], [L"0", L"0.5", L"1"]),
                    xticklabelsize=ticklabelsize, yticklabelsize=ticklabelsize, xscale=log10,
                    limits=(5e-9, 2., -0.01, 1.02))
    #
    ecdfplot!(ax_dist_inset, weights, color=(colorgrad[11], 1.), linewidth=linewidth)

    rowsize!(g_dist, 1, Relative(0.08))

    (!isdir(save_path)) && (mkpath(save_path))
    save(joinpath(save_path, string("supp_fig_4.png")), fig)
    # img = GLMakie.colorbuffer(fig.scene)
    # save(joinpath(save_path, string("supp_fig_4.tiff")), img)
end