using DrWatson
@quickactivate "AggregateScaling"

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

function brokenAxis!(fig, ax_top, ax_bottom; plt_angle=pi/8, linelength=30)
    hidexdecorations!(ax_top, grid=false)
    ax_top.bottomspinevisible = false; ax_bottom.topspinevisible = false
    linkxaxes!(ax_top, ax_bottom)

    segments = lift(
            @lift($(ax_top.yaxis.attributes.endpoints)[1]),
            @lift($(ax_bottom.yaxis.attributes.endpoints)[2]),
            @lift($(ax_top.elements[:yoppositeline][1])[1]),
            @lift($(ax_bottom.elements[:yoppositeline][1])[2]),
        ) do p1, p2, p3, p4
        ps = Point2f[p1, p2, p3, p4]

        map(ps) do p
            a = p + Point2f(cos(plt_angle), sin(plt_angle)) * 0.5 * linelength
            b = p - Point2f(cos(plt_angle), sin(plt_angle)) * 0.5 * linelength
            (a, b)
        end
    end

    linesegments!(fig.scene, segments, color=:black)
end

sigmaI_N(N; sigma_x=1., sigma_w=1.) = sqrt(log1p((exp(sigma_x^2 + sigma_w^2) - 1.) / N))

# Whisker tops per timepoint, pooling both conditions (no outliers shown)
whiskTop(v; bx_range=1.5) = begin
    q1, q3 = quantile(v, .25), quantile(v, .75)
    maximum(v[v .<= q3 + bx_range*(q3 - q1)])
end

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
# Grayscale- and colour-blind-safe palette (revision)
####################################################################
# Gradient through anchor colours, interpolated linearly in CIELAB:
# lightness changes monotonically, so the gradient reads correctly in grayscale.
function labramp(anchors, n::Integer)
    labs = [convert(Lab, RGB{Float64}(a)) for a in anchors]
    seg = length(labs) - 1
    out = Vector{RGB{Float64}}(undef, n)
    for i in 1:n
        t = n == 1 ? 0. : (i - 1) / (n - 1) * seg
        k = min(floor(Int, t), seg - 1)
        f = t - k
        a, b = labs[k+1], labs[k+2]
        out[i] = convert(RGB{Float64}, Lab((1 - f) * a.l + f * b.l, (1 - f) * a.a + f * b.a, (1 - f) * a.b + f * b.b))
    end
    return out
end

# --- Shared semantic colours
col_crit = colorant"#BC2C10"        # critical ratio / boundary (original red-orange, L* 42)

# --- Figure 2: regimes
reg_fill_mono = colorant"#74A2EE"   # monotonic fill, original blue (L* 66)
reg_fill_osc = colorant"#FDCB79"    # oscillatory fill, original yellow-orange (L* 84)
reg_fail_bg = colorant"#F3F3F3"     # failed homeostasis: hatch background, original gray (L* 96)
reg_fail_hatch = colorant"#ABABAB"  # failed homeostasis: hatch lines, original gray (L* 70)
reg_line_mono = colorant"#5490EF"   # monotonic trace, original blue (L* 60)
reg_line_osc = colorant"#EFB586"    # oscillatory trace, original tan (L* 78)
stream_cmap = [get(colorschemes[:copper], x) for x in range(.75, .38; length=64)]   # 2b, slow -> fast
ramp_tauy = [colorant"#FFCF67", colorant"#F5B668", colorant"#E89C67", colorant"#D98665", colorant"#C27165", colorant"#A96168", colorant"#885473", colorant"#5E487D", colorant"#393C78"]   # 2d: original managua path, L* 85 -> 28
ramp_ratio = [colorant"#79D1F2", colorant"#73A3DC", colorant"#6C79BA", colorant"#734F7B", colorant"#67252C"]   # 2e: original managua path, L* 80 -> 25
col_Syy = colorant"#702B2F"         # 2f Σ_yy (original dark red, L* 28)
col_Srr = colorant"#5A69A9"         # 2f Σ_ρρ (original blue, L* 46)
col_refN = colorant"#9B9B9B"        # 2f 1/N reference (original gray, L* 64)

# --- Figure 3: experimental conditions and overlays (original hues)
fills_ttx = [colorant"#2FBAFC", colorant"#00717E", colorant"#1B9C6D"]   # w/ astr. (somatic) L* 71, w/ astr. (bath) L* 43, w/o astr. (bath) L* 57
col_fit = colorant"#001478"         # fitted power law (original navy, L* 15)
col_data = colorant"#FFD273"        # data points (original yellow, L* 86)
col_crit3 = colorant"#8B0000"       # critical ratio on the fills (original dark red, L* 28)

# --- Figure 4
colors_ratio = [colorant"#638CC8", colorant"#944732", colorant"#EEAE61"]   # ratios 10^2 (blue, L* 58), 10^1 (brown-red, L* 40), 10^0 (orange, L* 76)
col_osc_star = colorant"#FF8A64"    # oscillatory-regime stars, original orange lightened (L* 70, black outline)
col_with = colorant"#A93726"        # w/ scaling (original red, L* 40)
col_without = colorant"#8B8B8B"     # w/o scaling (original gray, L* 58)
col_ref = colorant"#69D180"         # reference time point marker (original green, L* 76)

# --- Figure 5
rdp_w_anchors = [colorant"#FEEAE3", colorant"#F68F7D", colorant"#CE2D3C"]
rdp_wo_anchors = [colorant"#9AD3F6", colorant"#4D81BF", colorant"#252E86"]   # w/o RDP: light sky blue -> navy, L* 82 -> 24
col_pre = colorant"#94D9E0"         # pre-lesion (original cyan, L* 83)
col_post = colorant"#AA8EE4"        # post-lesion (original lavender, L* 65)
col_noprune = colorant"#008A5E"     # control: no pruning (original green, L* 51)
col_single = colorant"#FD884F"      # control: single compartment (original orange, L* 69)

# --- Supplementary figures
col_exact = colorant"#58CD7C"       # approx: exact (original green, L* 74)
col_approx = colorant"#0F8F9E"      # approx: approximation (original teal, L* 54)
col_err = colorant"#AF0024"         # approx: error (original coolwarm red, L* 36)
err_anchors = [colorant"#BBCBFF", colorant"#AABFFF", colorant"#98B5FF", colorant"#87A8F5", colorant"#849FD3", colorant"#8595B1", colorant"#8B8785", colorant"#977767", colorant"#9F664C", colorant"#A45336", colorant"#A73D24", colorant"#A61B18", colorant"#9B001F"]   # error volume: original coolwarm path, L* 82 (blue) -> 32 (red)
cols_layers = [colorant"#007F8D", colorant"#FFCB59", colorant"#F68149"]   # pruning: OML L* 48, IML L* 84, DG L* 66
meta_cols = [colorant"#C8543E", colorant"#DDDCDC", colorant"#85A4FF"]   # metaplasticity: upscaling L* 51, steady L* 88, downscaling L* 69
col_hist_lognorm = colorant"#B5CDE1" # lognormality histogram (original steelblue at 40 %)
col_hist_drive = colorant"#86B5DD"  # input-drive histogram (original cm50[43] at 80 %)



####################################################################
####################################################################
####################################################################
# _______________ --- Figure 1 (illustrations) --- _______________ #
####################################################################
####################################################################
####################################################################
function makeFigure1()
    fig = Figure(size=(4011, 4546), figure_padding=50)

    g_illus = fig[1:5, 1] = GridLayout()
    g_model = fig[6:9, 1] = GridLayout()
    
    # Define text size parameters
    subplotlabelsize = 78

    ############################################### 
    ### 1.a. Model illustration 
    ###############################################
    img_illus = load(assetpath(joinpath(datadir(), "model_illustration/figure_1A.png")))

    ax_illus = Axis(g_illus[1, 1], aspect=DataAspect(),
                # padding=0,
                xautolimitmargin = (0, 0),
                yautolimitmargin = (0, 0))
    image!(ax_illus, rotr90(img_illus))

    hidespines!(ax_illus)
    hidedecorations!(ax_illus)

    ############################################### 
    ### 1.a. Model processes 
    ###############################################
    img_model = load(assetpath(joinpath(datadir(), "model_illustration/figure_1B.png")))

    ax_model = Axis(g_model[1, 1], aspect=DataAspect(),
                xautolimitmargin = (0, 0),
                yautolimitmargin = (0, 0))
    image!(ax_model, rotr90(img_model))

    hidespines!(ax_model)
    hidedecorations!(ax_model)

    ###########################################################################
    # Add subplot labels
    Label(g_illus[1, 1, TopLeft()], L"\textbf{a}",
        fontsize=subplotlabelsize,
        font=:bold,
        padding=(0, 50, 5, 0),
        halign=:right)
    #
    Label(g_model[1, 1, TopLeft()], L"\textbf{b}",
            fontsize=subplotlabelsize,
            font=:bold,
            padding=(0, 50, 5, 0),
            halign=:right)
    #
    rowgap!(fig.layout, 5, Relative(0.07))


    (!isdir(save_path)) && (mkpath(save_path))
    save(joinpath(save_path, string("figure_1.png")), fig)
end

####################################################################
####################################################################
####################################################################
# _____________ --- Figure 2 (analytical model) --- ______________ #
####################################################################
####################################################################
####################################################################
function makeFigure2()
    fig = Figure(size=(4686, 3046), figure_padding=50)

    g_bifur = fig[1:6, 1:7] = GridLayout()
    g_phase = fig[1:6, 8:16] = GridLayout()
    g_resp = fig[1:6, 17:24] = GridLayout()

    g_var_y = fig[7:12,  1:10] = GridLayout()
    g_var_z = fig[7:12, 12:18] = GridLayout()
    g_largeN = fig[7:12, 19:24] = GridLayout()
    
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
    ### 1.a. Bifurcation plot 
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

    ax_bifur = Axis(g_bifur[1,1],
            xlabel=L"I_0/y_T", xlabelsize=labelsize, 
            ylabel=L"\tau_\rho / \tau_y", ylabelsize=labelsize, ylabelrotation=π/2,
            xticks=([1, 2, 3, 4], [L"1", L"2", L"3", L"4"]), xticklabelsize=ticklabelsize,
            yticks=([0, 5, 10], [L"0", L"5", L"10"]), yticklabelsize=ticklabelsize,
            limits=(minimum(x_vals), maximum(x_vals), minimum(τ_ratio), maximum(τ_ratio)))
    #
    # Failed homeostasis (u_max x < y_T): thin hatching, drawn below the heatmap
    poly!(ax_bifur, Rect2f(minimum(x_vals), minimum(τ_ratio), yT/umax - minimum(x_vals), maximum(τ_ratio) - minimum(τ_ratio)),
          color=Makie.LinePattern(direction=Vec2f(1, 1), width=2, tilesize=(80, 80),
                                  linecolor=reg_fail_hatch, background_color=reg_fail_bg))
    heatmap!(ax_bifur, x_vals, τ_ratio, Z, colormap=[(reg_fill_mono, .8), (reg_fill_osc, .8)], colorrange=(0,1), nan_color=:transparent)
    lines!(ax_bifur, x_vals, boundary; color=col_crit, linewidth=linewidth*2)
    text!(ax_bifur, 1.8, 2., text=L"\text{oscillatory}", align=(:left,:center), color=:black, fontsize=textsize, rotation=π/6)
    text!(ax_bifur, .7, 7, text=L"\text{monotonic}", align=(:left,:center), color=:black, fontsize=textsize, rotation=π/6)\
    text!(ax_bifur, .3, 1.5, text=L"\text{failed homeostasis}", align=(:left,:center), color=:black, fontsize=textsize, rotation=π/2)

    ###############################################
    ### 1.b. Phase plane analysis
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
            colormap=stream_cmap,
            density=density,
            arrow_size=arrowsize,
            linewidth=phaselinewidth)
    #
    lines!(ax_osc, ws, P_osc.x_in .* ws, linewidth=linewidth, color=col_crit, linestyle=:dash)
    lines!(ax_osc, ones(length(ys)) * P_osc.w_max, ys, linewidth=linewidth, color=:black)
    lines!(ax_osc, ws, ones(length(ws)) * P_osc.y_tar, linewidth=linewidth, color=:black, linestyle=:dash)

    ax_stb = Axis(g_phase[3, 2:7],
            xticks=([0, 0.5, 1, 1.5, 2], [L"0", L"0.5", L"1", L"1.5", L"2"]), xticklabelsize=ticklabelsize,
            yticks=([0.5, 1, 1.5, 2], [L"0.5", L"1", L"1.5", L"2"]), yticklabelsize=ticklabelsize,
            xlabel=L"\text{resource pool, } \rho", xlabelsize=labelsize,
            limits=(0, 2.1, 0, 2.2))
    #
    streamplot!(ax_stb, f_stb, ws, ys, 
            colormap=stream_cmap,
            density=density,
            arrow_size=arrowsize,
            linewidth=phaselinewidth)
    #
    lines!(ax_stb, ws, P_stb.x_in .* ws, linewidth=linewidth, color=col_crit, linestyle=:dash)
    lines!(ax_stb, ones(length(ys)) * P_stb.w_max, ys, linewidth=linewidth, color=:black)
    lines!(ax_stb, ws, ones(length(ws)) * P_stb.y_tar, linewidth=linewidth, color=:black, linestyle=:dash)

    Colorbar(g_phase[1, 2:8], colormap=stream_cmap,
            width=Relative(.7), vertical=false,
            ticks=([0, 1], [L"\text{slow}", L"\text{fast}"]),
            label=L"\text{speed along trajectory}", size=colorbarsize,
            labelsize=colorbarlabelsize, labelpadding=-10,
            ticklabelsize=colorbarticklabelsize)
    #
    linkxaxes!(ax_osc, ax_stb)
    hidexdecorations!(ax_osc, grid=false, ticks=false, label=true, ticklabels=true)

    for (i, (label, color)) in enumerate(zip([L"\text{oscillatory}", L"\text{monotonic}"], [(reg_fill_osc, .8), (reg_fill_mono, .8)]))
        Box(g_phase[i+1, 8], color=color)
        Label(g_phase[i+1, 8], label, rotation=pi/2, tellheight=false, fontsize=textsize)
    end
    colgap!(g_phase, 7, 0)

    Label(g_phase[:, 1], L"\text{activity sensor, } y",
        rotation=0.5*π,
        fontsize=labelsize,
        padding = (-50, 0, 5, 0))
    #
    ###############################################
    ### 1.c. Responses for varying inputs 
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
    x_vals = [1.5, 0.75]
    τe_values = [.5, 1., 4., 6.]
    colors = [reg_line_osc, reg_line_mono]       # [oscillatory, monotonic]
    lstyles = [:solid, (:dash, :dense), (:dashdot, :dense), :dot]

    ax_resp_top = Axis(g_resp[2, 2],
        xlabel=L"\text{time, } t", xlabelsize=labelsize,
        xticks=([0, 5, 10, 15, 20], [L"0", L"5", L"10", L"15", L"20"]), xticklabelsize=ticklabelsize,
        yticks=([1., 1.2, 1.4], [L"1", L"1.2", L"1.4"]), yticklabelsize=ticklabelsize,
        limits=(0., 16., 0.9, 1.47))
    #
    hlines!(ax_resp_top, [yT], color=:gray, linestyle=(:dash, :loose), linewidth=linewidth/2)
    for (τe, lstyle) in zip(τe_values, lstyles)
        p = (τe, τa, x_vals[1], yT, wmax)
        prob = ODEProblem(sys!, u0, tspan, p)
        sol = solve(prob, Tsit5(); saveat=0.1)
        if τe == τe_values[1] || τe == τe_values[2]
            lines!(ax_resp_top, sol.t, sol[2, :], color=colors[1], linewidth=linewidth, linestyle=lstyle)
        elseif τe == τe_values[3]
            lines!(ax_resp_top, sol.t, sol[2, :], color=col_crit, linewidth=linewidth*1.2, linestyle=lstyle)
        else
            lines!(ax_resp_top, sol.t, sol[2, :], color=colors[2], linewidth=linewidth, linestyle=lstyle)
        end
    end
    text!(ax_resp_top, 11.3, 1.35, text=L"I_0 / y_T = %$(x_vals[1])", align=(:left, :center), color=:black, fontsize=textsize)

    ax_resp_bottom = Axis(g_resp[3, 2],
        xlabel=L"\text{time, } t", xlabelsize=labelsize,
        xticks=([0, 5, 10, 15, 20], [L"0", L"5", L"10", L"15", L"20"]), xticklabelsize=ticklabelsize,
        yticks=([0.8, 0.9, 1.], [L"0.8", L"0.9", L"1"]), yticklabelsize=ticklabelsize,
        limits=(0., 16., 0.75, 1.04))
    #
    hlines!(ax_resp_bottom, [yT], color=:gray, linestyle=(:dash, :loose), linewidth=linewidth/2)
    for (τe, lstyle) in zip(τe_values, lstyles)
        p = (τe, τa, x_vals[2], yT, wmax)
        prob = ODEProblem(sys!, u0, tspan, p)
        sol = solve(prob, Tsit5(); saveat=0.1)
        if τe == τe_values[1]
            lines!(ax_resp_bottom, sol.t, sol[2, :], color=colors[1], linewidth=linewidth, linestyle=lstyle)
        elseif τe == τe_values[2]
            lines!(ax_resp_bottom, sol.t, sol[2, :], color=col_crit, linewidth=linewidth, linestyle=lstyle)
        else
            lines!(ax_resp_bottom, sol.t, sol[2, :], color=colors[2], linewidth=linewidth, linestyle=lstyle)
        end
    end
    text!(ax_resp_bottom, 10.8, 0.8, text=L"I_0 / y_T = %$(x_vals[2])", align=(:left, :center), color=:black, fontsize=textsize)

    linkxaxes!(ax_resp_top, ax_resp_bottom)
    hidexdecorations!(ax_resp_top, grid=false, ticks=false, label=true, ticklabels=true)

    Label(g_resp[2:3, 1], L"\text{activity sensor, } y",
        rotation=0.5*π,
        fontsize=labelsize,
        padding = (-150, 0, 5, 0))
    #

    gr_linest = [LineElement(linewidth=linewidth, linestyle=lstyle, color=:gray) for lstyle in lstyles]
    Legend(g_resp[1, 2],
        [gr_linest],
        [[L"%$(τe)" for τe in τe_values]],
        [L"\mathbf{\tau_\rho / \tau_y}"],
        orientation=:vertical, padding=(0, 0, 0, -120), framevisible=false,
        labelsize=legendlabelsize, titlesize=legendlabelsize,
        patchsize=(linewidth*8, linewidth*8), nbanks=5,
        titleposition=:top, tellheight=false, tellwidth=false, groupgap=30
    )
    rowsize!(g_resp, 1, Relative(0.05))

    ###############################################
    ### 1.d. Σ_yy and Σ_uu vs τ_e for varying τ_a 
    ###############################################
    τz = 1.
    sigma_I = .0167     # This if from the normalised FW-approximation (Fig. 1b)
    τa_vals = collect(.1:.1:10.)
    τe_vals = range(0.1, 100, length=600)

    # Discrete gradients
    y_colors = labramp(ramp_tauy, length(τa_vals))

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
                ylabel=L"\Sigma_{\rho \rho} \times 10^{-4}", ylabelsize=labelsize,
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
    ### 1.e. non-monotonic U-shape
    ###############################################
    τa = 1.
    τe_vals = collect(.1:.1:10.)
    τz_vals = range(0.05, 100, length=600)
 
    z_colors = labramp(ramp_ratio, length(τe_vals))
 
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
    ### 1.f. Σs for large N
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
    lines!(ax_largeN, N_vals, Σ_yy_N, linewidth=linewidth, color=col_Syy, label=L"\Sigma_{yy}")
    lines!(ax_largeN, N_vals, Σ_uu_N, linewidth=linewidth, color=col_Srr, label=L"\Sigma_{\rho \rho}")
    lines!(ax_largeN, N_vals, ref_N, linewidth=linewidth, color=col_refN, linestyle=:dash, label=L"\propto 1/N")
    axislegend(ax_largeN, position=:rt, labelsize=ticklabelsize, patchsize=(linewidth*5, linewidth*5), framevisible=false)
    ###########################################################################
    # Add subplot labels
    Label(g_bifur[1, 1, TopLeft()], L"\textbf{a}",
            fontsize=subplotlabelsize,
            font=:bold,
            padding=(0, 150, 5, 0),
            halign=:right)
    #
    Label(g_phase[1, 1, TopLeft()], L"\textbf{b}",
            fontsize=subplotlabelsize,
            font=:bold,
            padding=(0, 50, 5, 0),
            halign=:right)
    #
    Label(g_resp[1, 1, TopLeft()], L"\textbf{c}",
            fontsize=subplotlabelsize,
            font=:bold,
            padding=(0, 150, 5, 0),
            halign=:right)
    #
    Label(g_var_y[1, 1, TopLeft()], L"\textbf{d}",
            fontsize=subplotlabelsize,
            font=:bold,
            padding=(0, 150, 5, 0),
            halign=:right)
    #
    Label(g_var_z[1, 1, TopLeft()], L"\textbf{e}",
            fontsize=subplotlabelsize,
            font=:bold,
            padding=(0, 150, 5, 0),
            halign=:right)
    #
    Label(g_largeN[1, 1, TopLeft()], L"\textbf{f}",
            fontsize=subplotlabelsize,
            font=:bold,
            padding=(0, 150, 5, 0),
            halign=:right)
    #
    rowgap!(fig.layout, 6, Relative(0.08))
    colgap!(fig.layout, 7, Relative(0.03))
    colgap!(fig.layout, 16, Relative(0.04))
    colgap!(fig.layout, 10, Relative(0.02))
    colgap!(fig.layout, 18, Relative(0.03))

    (!isdir(save_path)) && (mkpath(save_path))
    save(joinpath(save_path, string("figure_2.png")), fig)
end


####################################################################
####################################################################
####################################################################
# _______________ --- Figure 3 (Replication) --- _________________ #
####################################################################
####################################################################
####################################################################

function makeFigure3()
    fig = Figure(size=(3514, 2489), figure_padding=100)
 
    g_repl = fig[1:2, 1] = GridLayout()
    g_coll = fig[1:2, 2] = GridLayout()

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

    fit_params = LsqFit.curve_fit(pwrlaw_offset, y_local, x_local, [1., 1., 0.])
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
        x_bath[ii] = tas_bath[tai]
        y_bath[ii] = mean(tes_bath[indices_te[indx:(indx+length(indxs_a)-1)]])
        indx = indx + length(indxs_a)
    end

    x_bath ./= 3_600_000    # This contains τₑ
    y_bath ./= 3_600_000    # This contains τₐ

    fit_params = LsqFit.curve_fit(pwrlaw_offset, y_bath, x_bath, [1., 1., 0.])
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

    colors_ttx = fills_ttx   # top, mid, bottom

    ###############################################
    # --- Make the plots
    # --- Ibata et al. (2008) - (somatic TTX)
    ax_local = Axis(g_repl[1, 1],
            ylabel=L"\tau_y \text{ (h)}", ylabelsize=labelsize, ylabelpadding=70,
            xticks=([.5, 1., 1.5, 2., 2.5], [L"0.5", L"1", L"1.5", L"2", L"2.5"]), xticklabelsize=ticklabelsize, 
            yticks=([3, 6, 9, 12], [L"3", L"6", L"9", L"12"]), yticklabelsize=ticklabelsize,
            xgridvisible=true, ygridvisible=true, limits=(.017, 2.4, 0, 11.))
    #
    heatmap!(ax_local, tes_local ./ 3_600_000., tas_local ./3_600_000., results_local .> 0, colormap=[:white, colors_ttx[1]])
    lines!(ax_local, tes_local ./ 3_600_000, pwrlaw_offset(tes_local ./ 3_600_000, [plo_local_a, plo_local_b, plo_local_c]), linewidth=linewidth, color=col_fit, label=L"\tau_y = %$(round(plo_local_a, digits=2)) \, \tau_\rho^{%$(round(plo_local_b, digits=2))} %$(round(plo_local_c, digits=2))") #color=(colorgrad[3], 1.),
    lines!(ax_local, y_local, x_local, linestyle=(:dash, :loose), color=col_data, linewidth=linewidth)
    axislegend(ax_local, position=:rt, labelsize=legendlabelsize, patchlinewidth=0, patchsize=(linewidth*0, linewidth*0), framevisible=false)
    lines!(ax_local, tau_crit(-1:3), -1:3, color=col_crit3, linestyle=:dash, linewidth=linewidth)
    ###############################################
    # --- Ibata et al. (2008) - (bath TTX)
    ax_bath = Axis(g_repl[2, 1],
            ylabel=L"\tau_y \text{ (h)}", ylabelsize=labelsize, ylabelpadding=40,
            xticks=([1., 2., 3., 4., 5., 6.], [L"1", L"2", L"3", L"4", L"5", L"6"]), xticklabelsize=ticklabelsize, 
            yticks=([0, 10, 20], [L"0", L"10", L"20"]), yticklabelsize=ticklabelsize,
            xgridvisible=true, ygridvisible=true, limits=(.017, 5.9, 0, 23.))
    #
    heatmap!(ax_bath, tes_bath ./ 3_600_000., tas_bath ./3_600_000., results_bath .> 0, colormap=[:white, colors_ttx[2]])
    lines!(ax_bath, tes_bath ./ 3_600_000, pwrlaw_offset(tes_bath ./ 3_600_000, [plo_bath_a, plo_bath_b, plo_bath_c]), linewidth=linewidth, color=col_fit, label=L"\tau_y = %$(round(plo_bath_a, digits=2)) \, \tau_\rho^{%$(round(plo_bath_b, digits=2))} %$(round(plo_bath_c, digits=2))") #color=(colorgrad[3], 1.),
    lines!(ax_bath, y_bath, x_bath, linestyle=(:dash, :loose), color=col_data, linewidth=linewidth)
    axislegend(ax_bath, position=:rt, labelsize=legendlabelsize, patchlinewidth=0, patchsize=(linewidth*0, linewidth*0), framevisible=false)
    lines!(ax_bath, tau_crit(-1:7), -1:7, color=col_crit3, linestyle=:dash, linewidth=linewidth)
    ###########################################################################
    # --- Turrigiano et al. (1998)
    ax_tur = Axis(g_repl[3, 1],
            ylabel=L"\tau_y \text{ (h)}", ylabelsize=labelsize,
            xlabel=L"\tau_\rho \text{ (h)}", xlabelsize=labelsize,
            xticks=([5, 10, 15, 20], [L"5", L"10", L"15", L"20"]), xticklabelsize=ticklabelsize, 
            yticks=([0, 50, 100, 150], [L"0", L"50", L"100", L"150"]), yticklabelsize=ticklabelsize,
            xgridvisible=true, ygridvisible=true, limits=(1., 23., 0, 150.5))
    #
    heatmap!(ax_tur, tes_tur ./ 3_600_000., tas_tur ./3_600_000., results_tur .> 0, colormap=[:white, colors_ttx[3]])
    lines!(ax_tur, tes_tur ./ 3_600_000, pwrlaw_offset(tes_tur ./ 3_600_000, [plo_tur_a, plo_tur_b, plo_tur_c]), linewidth=linewidth, color=col_fit, label=L"\tau_y = %$(round(plo_tur_a, digits=1)) \, \tau_\rho^{%$(round(plo_tur_b, digits=2))} %$(round(plo_tur_c, digits=1))") #color=(colorgrad[3], 1.),
    lines!(ax_tur, y_tur, x_tur, linestyle=(:dash, :loose), color=col_data, linewidth=linewidth)
    axislegend(ax_tur, position=:rt, labelsize=legendlabelsize, patchlinewidth=0, patchsize=(linewidth*0, linewidth*0), framevisible=false)
    lines!(ax_tur, tau_crit(-1:8), -1:8, color=col_crit3, linestyle=:dash, linewidth=linewidth)

    ###############################################
    ### 1.b. Data-collapse plot 
    ###############################################
    # Collapse data
    ta_col_local = (x_local .- plo_local_c) ./ plo_local_a
    te_col_local = y_local

    ta_col_bath = (x_bath .- plo_bath_c) ./ plo_bath_a
    te_col_bath = y_bath

    ta_col_tur = (x_tur .- plo_tur_c) ./ plo_tur_a
    te_col_tur = y_tur

    ax_coll = Axis(g_coll[1, 1],
            ylabel=L"\tau_\rho \text{ (h)}", xlabelsize=labelsize, xscale=log10,
            xlabel=L"(\tau_y - k) / c \text{ (h}^{-\lambda}\text{)}", ylabelsize=labelsize, yscale=log10,
            yticks=([10^(0), 10^(1.0)], [L"10^{0}", L"10^{1}"]), xticklabelsize=ticklabelsize,
            xticks=([10^(-1), 10^(0)], [L"10^{-1}", L"10^{0}"]), yticklabelsize=ticklabelsize)
    #
    lines!(ax_coll, ta_col_local, te_col_local, color=colors_ttx[1], linewidth=linewidth)
    lines!(ax_coll, ta_col_bath, te_col_bath, color=colors_ttx[2], linewidth=linewidth)
    lines!(ax_coll, ta_col_tur, te_col_tur, color=colors_ttx[3], linewidth=linewidth)

    Legend(g_coll[2, 1],
        [[PolyElement(color=c) for c in colors_ttx],
         [LineElement(linewidth=linewidth, color=col_fit),
          LineElement(linewidth=linewidth, color=col_data),
          LineElement(linewidth=linewidth, color=col_crit3)]],
        [[L"\text{w/ astrocytes (somatic)}", L"\text{w/ astrocytes (bath)}", L"\text{w/o astrocytes (bath)}"],
         [L"\text{fitted power law}", L"\text{data points}", L"\text{critical ratio } \tau_\rho/\tau_y"]],
        [L"\textbf{experimental condition}", L"\textbf{overlays}"],
        orientation=:vertical, framevisible=false,
        labelsize=legendlabelsize*.8, titlesize=legendlabelsize*.8,
        patchsize=(linewidth*8, linewidth*8),
        nbanks=1, titleposition=:top, groupgap=30,
        colgap=30, rowgap=30, valign=1.,
        padding=(20, 20, 20, 20),
        patchlabelgap=30, titlegap=30,
        tellheight=false, tellwidth=false)
    #
    rowsize!(g_coll, 1, Relative(0.4))
    rowgap!(g_coll, 1, Relative(0.05))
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
            padding=(0, 180, 5, 0),
            halign=:right)
    #
    colgap!(fig.layout, 1, Relative(0.03))
    colsize!(fig.layout, 1, Relative(0.55))

    (!isdir(save_path)) && (mkpath(save_path))
    save(joinpath(save_path, string("figure_3.png")), fig)
end


####################################################################
####################################################################
####################################################################
# ___________ --- Figure 4 (Numeric simulations) --- _____________ #
####################################################################
####################################################################
####################################################################
function makeFigure4()
    fig = Figure(size=(4686, 3514), figure_padding=100)

    g_traces = fig[1:9, 1:9] = GridLayout()     # sensor / activity example traces
    g_sse = fig[1:3, 10:24] = GridLayout()       # steady-state error
    g_over = fig[4:6, 10:24] = GridLayout()      # overshoot
    g_settle = fig[7:9, 10:24] = GridLayout()    # settling time

    g_stim = fig[10:15, 1:10] = GridLayout()      # stimulation: deviation traces
    g_cor = fig[10:15, 11:24] = GridLayout()      # stimulation: weight correlation

    # Define text size parameters
    labelsize = 82
    ticklabelsize = 64
    legendlabelsize = 74
    textsize = 74
    subplotlabelsize = 78

    # Define style parameters
    markersize = 35
    linewidth = 8
    whiskerwidth = .8
    errorwhisker = 30
    bx_range = 1.5 #2.

    # Define colors
    color_tr = cgrad(:cork25)[7]              # activity sensor
    color_act = cgrad(:cork25)[20]            # binned activity
    color_regime = col_osc_star                # oscillatory-regime marker
    color_ctr = col_with                      # with scaling
    color_ctr_dense = col_with                # with scaling (larger ratio)
    color_nrm = col_without                   # without scaling
    color_nrm_dense = col_without             # without scaling (larger ratio)

    ###############################################
    ### Shared sweep parameters
    ###############################################
    tau_y = [100., 200., 500.,
            1_000., 2_000., 5_000.,                 # 1 second, 2 seconds, 5 seconds
            10_000., 20_000., 30_000.,              # 10 seconds, 20 seconds, 30 seconds
            60_000., 120_000., 180_000.,            # 1 minute, 2 minutes, 3 minutes
            300_000., 600_000., 900_000.,           # 5 minutes, 10 minutes, 15 minutes
            1_800_000., 2_700_000., 3_600_000.,     # 30 minutes, 45 minutes, 1 hour
            5_400_000.                              # 1.5 hours
    ]                                               # Activity sensor time-constants (ms)

    tau_rho = ((2.23) ./ (tau_y ./ 3_600_000. .+ 0.96)) .* 3_600_000.
    x_vals = tau_rho ./ tau_y
    n_ratios = length(x_vals)

    T_sim = 200_000_000.                            # Total simulation time (ms)
    bin_size = 60_000                               # Binning window for firing rates (ms)
    dt_trace = 200_000.                             # Sampling interval of the sensor tracker (ms)
    t_stdp = 20_000_000.                            # STDP onset (ms)
    setpoint = 3.
    regime_threshold = .05                          # Mean undershoot above this marks the oscillatory regime
    ratio_idx = [10, 14, 18]                        # Example ratios shown as traces

    # Windows expressed as sample indices
    n_trace = round(Int, T_sim / dt_trace)
    i_ss_tr = round(Int, 0.6 * n_trace)             # Steady-state window (sensor)
    i_on_tr = round(Int, t_stdp / dt_trace) + 1     # First sample after STDP onset

    ###############################################
    ### Load grid-search data
    ###############################################
    data_folder = datadir("cluster/sims/sims/", "paper_tauy_grid_search_controls");
    sim_names = readdir(data_folder)
    data_folder_sc = datadir("cluster/sims/sims/", "paper_tauy_grid_search_onlyscale");
    sim_names_sc = readdir(data_folder_sc)
    n_seeds = length(sim_names) ÷ n_ratios

    data = wload(datadir(data_folder, sim_names[1]));
    n_act = length(binRates(data["results/times"], 1.:T_sim, binsize=bin_size))
    i_ss_act = round(Int, 0.6 * n_act)              # Steady-state window (binned activity)
    i_on_act = round(Int, 0.1 * n_act)              # First bin after STDP onset

    sse = zeros(n_ratios, n_seeds)                  # Steady-state error (sensor)
    ssf = zeros(n_ratios, n_seeds)                  # Steady-state fluctuation (sensor)
    sse_act = zeros(n_ratios, n_seeds)
    ssf_act = zeros(n_ratios, n_seeds)
    overshoot = zeros(n_ratios, n_seeds)
    undershoot = zeros(n_ratios, n_seeds)
    overshoot_act = zeros(n_ratios, n_seeds)
    undershoot_act = zeros(n_ratios, n_seeds)
    settle = zeros(n_ratios, n_seeds)               # Settling time in hours (sensor)
    settle_act = zeros(n_ratios, n_seeds)

    trace_ex = zeros(length(ratio_idx), n_trace, n_seeds)
    act_ex = zeros(length(ratio_idx), n_act, n_seeds)

    for sim in eachindex(sim_names)
        data = wload(datadir(data_folder, sim_names[sim]));
        seed, ratio = divrem(sim-1, n_ratios) .+ 1
        trace = data["trackers/trace_scale"]
        activity = binRates(data["results/times"], 1.:T_sim, binsize=bin_size)

        tail = trace[i_ss_tr:end]
        tail_act = activity[i_ss_act:end]
        fluct = maximum(abs.(tail .- setpoint))         # Noise ceiling (sensor)
        fluct_act = maximum(abs.(tail_act .- setpoint))

        sse[ratio, seed] = mean(tail) - setpoint
        ssf[ratio, seed] = std(tail)
        sse_act[ratio, seed] = mean(tail_act) - setpoint
        ssf_act[ratio, seed] = std(tail_act)

        overshoot[ratio, seed] = (maximum(trace[i_on_tr:end]) - setpoint) / setpoint
        overshoot_act[ratio, seed] = (maximum(activity[i_on_act:end]) - setpoint) / setpoint
        undershoot[ratio, seed] = max(setpoint - minimum(trace[i_on_tr:end]) - fluct, 0.) / setpoint
        undershoot_act[ratio, seed] = max(setpoint - minimum(activity[i_on_act:end]) - fluct_act, 0.) / setpoint

        # Last exit from the steady-state band, measured from STDP onset
        ls = findlast(tr -> abs(tr - setpoint) > fluct, trace)
        ls_act = findlast(tr -> abs(tr - setpoint) > fluct_act, activity)
        settle[ratio, seed] = isnothing(ls) ? 0. : (ls * dt_trace - t_stdp) / 3_600_000.
        settle_act[ratio, seed] = isnothing(ls_act) ? 0. : (ls_act * bin_size - t_stdp) / 3_600_000.

        if ratio in ratio_idx
            ex = findfirst(==(ratio), ratio_idx)
            trace_ex[ex, :, seed] .= trace
            act_ex[ex, :, seed] .= activity
        end
    end

    # Scaling-only controls (single seed per ratio)
    T_sc = 100_000_000.                             # Scaling-only runs are half length
    n_act_sc = length(binRates(wload(datadir(data_folder_sc, sim_names_sc[1]))["results/times"], 1.:T_sc, binsize=bin_size))
    trace_sc = zeros(length(ratio_idx), n_trace)
    act_sc = zeros(length(ratio_idx), n_act_sc)
    for (ex, sim) in enumerate(ratio_idx)
        data = wload(datadir(data_folder_sc, sim_names_sc[sim]));
        trace_sc[ex, :] .= data["trackers/trace_scale"]
        act_sc[ex, :] .= binRates(data["results/times"], 1.:T_sc, binsize=bin_size)
    end

    # Collapse over seeds
    mean_sse = vec(mean(sse, dims=2));  mean_ssf = vec(mean(ssf, dims=2))
    mean_sse_act = vec(mean(sse_act, dims=2));  mean_ssf_act = vec(mean(ssf_act, dims=2))
    regime = [mean(undershoot[x, :]) < regime_threshold ? 0. : 1. for x in 1:n_ratios]
    regime_act = [mean(undershoot_act[x, :]) < regime_threshold ? 0. : 1. for x in 1:n_ratios]

    x_vals_mult = repeat(x_vals, n_seeds)
    wdth = 0.4 .* x_vals_mult

    # Star markers sit a fixed fraction of the panel range above each group
    starPos(M, reg) = begin
        tops = vec(maximum(M, dims=2))
        pad = 0.08 * (maximum(tops) - minimum(M))
        (x_vals[reg .> 0], (tops .+ pad)[reg .> 0])
    end

    ###############################################
    ### 4.a. Example traces (sensor / activity)
    ###############################################
    t_lo = (10_000_000. - t_stdp) / 3_600_000.                 # Plot window start (hours)
    t_hi = (75_000_000. - t_stdp) / 3_600_000.                 # Plot window end (hours)
    tr_win = round(Int, (t_lo * 3_600_000. + t_stdp) / dt_trace):round(Int, (t_hi * 3_600_000. + t_stdp) / dt_trace)
    act_win = round(Int, (t_lo * 3_600_000. + t_stdp) / bin_size):round(Int, (t_hi * 3_600_000. + t_stdp) / bin_size)
    act_win_sc = first(act_win):min(last(act_win), n_act_sc)
    t_tr = (collect(tr_win) .* dt_trace .- t_stdp) ./ 3_600_000.
    t_act = (collect(act_win) .* bin_size .- t_stdp) ./ 3_600_000.

    dt_trace_sc = T_sc / n_trace
    t_on_sc = .1 * T_sc
    tr_win_sc = max(1, round(Int, (t_lo * 3_600_000. + t_on_sc) / dt_trace_sc)):min(n_trace, round(Int, (t_hi * 3_600_000. + t_on_sc) / dt_trace_sc))
    act_win_sc = max(1, round(Int, (t_lo * 3_600_000. + t_on_sc) / bin_size)):min(n_act_sc, round(Int, (t_hi * 3_600_000. + t_on_sc) / bin_size))
    t_tr_sc = (collect(tr_win_sc) .* dt_trace_sc .- t_on_sc) ./ 3_600_000.
    t_act_sc = (collect(act_win_sc) .* bin_size .- t_on_sc) ./ 3_600_000.

    ax_tr_top = Axis(g_traces[2, 1],
            yticks=([200., 400.], [L"200", L"400"]), yticklabelsize=ticklabelsize,
            limits=(t_lo, t_hi, 100., 400.))
    #
    ax_tr_bot = Axis(g_traces[3, 1],
            ylabel=L"\text{       activity sensor (Hz)}", ylabelsize=labelsize * .87, ylabelpadding=50,
            yticks=([3, 40, 80], [L"\textbf{3}", L"40", L"80"]), yticklabelsize=ticklabelsize,
            limits=(t_lo, t_hi, -0.1, 95.))
    #
    ax_act_top = Axis(g_traces[4, 1],
            yticks=([200., 400.], [L"200", L"400"]), yticklabelsize=ticklabelsize,
            limits=(t_lo, t_hi, 100., 400.))
    #
    ax_act_bot = Axis(g_traces[5, 1],
            xlabel=L"\text{simulation time (h)}", xlabelsize=labelsize,
            ylabel=L"\text{   observed activity (Hz)}", ylabelsize=labelsize * .87, ylabelpadding=50,
            xticks=([0, 5, 10, 15, 20], [L"0", L"5", L"10", L"15", L"20"]), xticklabelsize=ticklabelsize,
            yticks=([3, 40, 80], [L"\textbf{3}", L"40", L"80"]), yticklabelsize=ticklabelsize,
            limits=(t_lo, t_hi, -1., 95.))
    #
    for ex in eachindex(ratio_idx)
        m_tr = vec(mean(trace_ex[ex, :, :], dims=2))[tr_win]
        m_act = vec(mean(act_ex[ex, :, :], dims=2))[act_win]
        for ax in (ax_tr_top, ax_tr_bot)
            lines!(ax, t_tr, m_tr, linewidth=linewidth*1.2, color=(colors_ratio[ex], 1.))
        end
        for ax in (ax_act_top, ax_act_bot)
            lines!(ax, t_act, m_act, linewidth=linewidth*1.2, color=(colors_ratio[ex], 1.))
        end
        for ax in (ax_tr_top, ax_tr_bot)
            lines!(ax, t_tr_sc, trace_sc[ex, tr_win_sc], linewidth=linewidth*1.2, color=(colors_ratio[ex], .8), linestyle=(:dash, :dense))
        end
        for ax in (ax_act_top, ax_act_bot)
            lines!(ax, t_act_sc, act_sc[ex, act_win_sc], linewidth=linewidth*1.2, color=(colors_ratio[ex], .8), linestyle=(:dash, :dense))
        end
    end
    #
    for ax in (ax_tr_bot, ax_act_bot)
        hlines!(ax, setpoint, linestyle=:dot, linewidth=linewidth, color=(:gray, 1.))
    end
    
    vspan!(ax_tr_bot, t_lo, 0., ymin=0., ymax=1., color=(:gray, .15))
    vspan!(ax_act_bot, t_lo, 0., ymin=0., ymax=1., color=(:gray, .15))
    vspan!(ax_tr_top, t_lo, 0., ymin=0., ymax=1., color=(:gray, .15))
    vspan!(ax_act_top, t_lo, 0., ymin=0., ymax=1., color=(:gray, .15))
    text!(ax_tr_bot, -0.8, 20., text=L"\text{no STDP}", rotation=.5*π, fontsize=textsize*.8, color=:gray20)
    text!(ax_act_bot, -0.8, 20., text=L"\text{no STDP}", rotation=.5*π, fontsize=textsize*.8, color=:gray20)
    
    brokenAxis!(fig, ax_tr_top, ax_tr_bot, linelength=40)
    brokenAxis!(fig, ax_act_top, ax_act_bot, linelength=35)
    hidexdecorations!(ax_tr_bot, grid=false, ticks=false, label=true, ticklabels=true)

    Legend(g_traces[1, 1],
        [[LineElement(linewidth=linewidth, color=(c, 1.)) for c in colors_ratio]],
        [[L"10^{%$(floor(Int, log10(x_vals[i])))}" for i in ratio_idx]],
        [L"\text{order of magnitude of } \mathbf{\tau_\rho / \tau_y}"],
        orientation=:horizontal,
        labelsize=legendlabelsize*.9, titlesize=legendlabelsize*.9,
        patchsize=(linewidth*8, linewidth*8), nbanks=1,
        titleposition=:top, groupgap=80, colgap=30,
        tellheight=false, tellwidth=false)
    #
    rowsize!(g_traces, 1, Relative(0.08))
    rowsize!(g_traces, 2, Relative(0.10))
    rowsize!(g_traces, 4, Relative(0.10))
    rowgap!(g_traces, 1, Relative(0.04))
    rowgap!(g_traces, 2, Relative(0.005))
    rowgap!(g_traces, 4, Relative(0.005))
    rowgap!(g_traces, 3, Relative(0.04))

    ###############################################
    ### 4.b. Steady-state error and fluctuation
    ###############################################
    ax_sse = Axis(g_sse[1, 1], xscale=log10,
            ylabel=L"\text{sse (Hz)}", ylabelsize=labelsize,
            yticks=([-2.5, 0., 2.5], [L"-2.5", L"0", L"2.5"]), yticklabelsize=ticklabelsize,
            limits=(nothing, nothing, -4., 4.))
    #
    scatter!(ax_sse, x_vals_mult, vec(sse), color=(color_tr, 0.35), markersize=markersize*0.5) # Added new
    errorbars!(ax_sse, x_vals, mean_sse, mean_ssf, color=:gray20, whiskerwidth=errorwhisker, linewidth=linewidth*.6)
    scatter!(ax_sse, x_vals, mean_sse, color=color_tr, markersize=markersize)
    scatter!(ax_sse, starPos(mean_sse .+ (3 .* mean_ssf), regime)..., color=color_regime, markersize=markersize, marker=:star6, strokecolor=:black, strokewidth=linewidth*.3)
    #
    ax_sse_act = Axis(g_sse[1, 2], xscale=log10,
            yticks=([-0.2, 0., 0.2], [L"-0.2", L"0", L"0.2"]), yticklabelsize=ticklabelsize,
            limits=(nothing, nothing, -0.35, 0.4))
    #
    scatter!(ax_sse_act, x_vals_mult, vec(sse_act), color=(color_act, 0.35), markersize=markersize*0.5) # Added new
    errorbars!(ax_sse_act, x_vals, mean_sse_act, mean_ssf_act, color=:gray20, whiskerwidth=errorwhisker, linewidth=linewidth*.6)
    scatter!(ax_sse_act, x_vals, mean_sse_act, color=color_act, markersize=markersize)
    scatter!(ax_sse_act, starPos(mean_sse_act .+ (1.2 .* mean_ssf_act), regime_act)..., color=color_regime, markersize=markersize, marker=:star6, strokecolor=:black, strokewidth=linewidth*.3)

    spread_tr  = maximum(vec(maximum(sse, dims=2) .- minimum(sse, dims=2)))          # Largest across-seed range (sensor)
    spread_act = maximum(vec(maximum(sse_act, dims=2) .- minimum(sse_act, dims=2)))  # Largest across-seed range (activity)
    @info "max across-seed range of sse (Hz)" spread_tr spread_act

    ###############################################
    ### 4.c. Overshoot
    ###############################################
    ax_over = Axis(g_over[1, 1], xscale=log10,
            ylabel=L"\text{overshoot}", ylabelsize=labelsize, ylabelpadding=90.,
            yticks=([18., 24., 30.], [L"18", L"24", L"30"]), yticklabelsize=ticklabelsize,
            limits=(nothing, nothing, 13., 35.))
    #
    boxplot!(ax_over, x_vals_mult, vec(overshoot), width=wdth, range=bx_range,
            color=color_tr, whiskerwidth=whiskerwidth, show_outliers=false,
            whiskerlinewidth=linewidth*.7, medianlinewidth=linewidth*.7)
    scatter!(ax_over, starPos(overshoot, regime)..., color=color_regime, markersize=markersize, marker=:star6, strokecolor=:black, strokewidth=linewidth*.3)
    #
    ax_over_act = Axis(g_over[1, 2], xscale=log10,
            yticks=([28., 29., 30.], [L"28", L"29", L"30"]), yticklabelsize=ticklabelsize,
            limits=(nothing, nothing, 27.5, 30.9))
    #
    boxplot!(ax_over_act, x_vals_mult, vec(overshoot_act), width=wdth, range=bx_range,
            color=color_act, whiskerwidth=whiskerwidth, show_outliers=false,
            whiskerlinewidth=linewidth*.7, medianlinewidth=linewidth*.7)
    scatter!(ax_over_act, starPos(overshoot_act, regime_act)..., color=color_regime, markersize=markersize, marker=:star6, strokecolor=:black, strokewidth=linewidth*.3)

    colgap!(g_over, 1, Relative(0.05))
    ###############################################
    ### 4.d. Settling time
    ###############################################
    ax_settle = Axis(g_settle[1, 1], xscale=log10,
            xlabel=L"\tau_\rho / \tau_y", xlabelsize=labelsize,
            ylabel=L"\text{settling time (h)}", ylabelsize=labelsize, ylabelpadding=90.,
            yticks=([8., 18., 28.], [L"8", L"18", L"28"]), yticklabelsize=ticklabelsize,
            xticks=([1., 100., 10_000.], [L"10^0", L"10^2", L"10^4"]), xticklabelsize=ticklabelsize,
            limits=(nothing, nothing, 4., 32.))
    #
    boxplot!(ax_settle, x_vals_mult, vec(settle), width=wdth, range=bx_range,
            color=color_tr, whiskerwidth=whiskerwidth, show_outliers=false,
            whiskerlinewidth=linewidth*.7, medianlinewidth=linewidth*.7)
    scatter!(ax_settle, starPos(settle, regime)..., color=color_regime,
            markersize=markersize, marker=:star6, strokecolor=:black, strokewidth=linewidth*.3)
    #
    ax_settle_act = Axis(g_settle[1, 2], xscale=log10,
            xlabel=L"\tau_\rho / \tau_y", xlabelsize=labelsize,
            yticks=([8., 18., 28.], [L"8", L"18", L"28"]), yticklabelsize=ticklabelsize,
            xticks=([1., 100., 10_000.], [L"10^0", L"10^2", L"10^4"]), 
            xticklabelsize=ticklabelsize, 
            limits=(nothing, nothing, 4., 32.))
    #
    boxplot!(ax_settle_act, x_vals_mult, vec(settle_act), width=wdth, range=bx_range,
            color=color_act, whiskerwidth=whiskerwidth, show_outliers=false,
            whiskerlinewidth=linewidth*.7, medianlinewidth=linewidth*.7)
    scatter!(ax_settle_act, starPos(settle_act, regime_act)..., color=color_regime,
            markersize=markersize, marker=:star6, strokecolor=:black, strokewidth=linewidth*.3)
    #
    colgap!(g_settle, 1, Relative(0.05))

    ###########
    Label(g_sse[1, 1, Top()], L"\text{activity sensor}", valign=:bottom,
            fontsize=textsize, padding=(0, 0, 20, 0))
    Label(g_sse[1, 2, Top()], L"\text{observed activity}", valign=:bottom,
            fontsize=textsize, padding=(0, 0, 20, 0))
    #

    linkxaxes!(ax_sse, ax_over, ax_settle)
    linkxaxes!(ax_sse_act, ax_over_act, ax_settle_act)
    for ax in (ax_sse, ax_sse_act, ax_over, ax_over_act)
        hidexdecorations!(ax, grid=false, ticks=false, label=true, ticklabels=true)
    end

    ###############################################
    ### Stimulation: load data
    ###############################################
    data_folder = datadir("cluster/sims/sims/", "paper_stimulation");
    sim_names = readdir(data_folder)
    data_folder_nrm = datadir("cluster/sims/sims/", "paper_stimulation_noscale");
    sim_names_nrm = readdir(data_folder_nrm)
    n_seeds_stim = length(sim_names) ÷ n_ratios

    timesteps = sort([463, 499, 508, 749, 760, 994])
    t_ref = 499                                     # Reference sample for the weight correlation
    stim_idx = [15]#, 18]                             # Example ratios shown as traces
    t_hours = (timesteps .- t_ref) .* dt_trace ./ 3_600_000.

    cor_ctr = zeros(length(timesteps), length(sim_names))
    cor_nrm = zeros(length(timesteps), length(sim_names_nrm))
    dev_tr = zeros(2, length(stim_idx), n_trace, n_seeds_stim)      # |sensor - setpoint|
    dev_act = zeros(2, length(stim_idx), n_act, n_seeds_stim)       # |activity - setpoint|

    for (cnd, (folder, names, C)) in enumerate([(data_folder, sim_names, cor_ctr), (data_folder_nrm, sim_names_nrm, cor_nrm)])
        for sim in eachindex(names)
            data = wload(datadir(folder, names[sim]));
            seed, ratio = divrem(sim-1, n_ratios) .+ 1
            w_ref = data["trackers/weights"][1:1000, t_ref]
            for (indx, timestep) in enumerate(timesteps)
                C[indx, sim] = cor(w_ref, data["trackers/weights"][1:1000, timestep])
            end
            if ratio in stim_idx
                ex = findfirst(==(ratio), stim_idx)
                dev_tr[cnd, ex, :, seed] .= abs.(data["trackers/trace_scale"] .- setpoint)
                dev_act[cnd, ex, :, seed] .= abs.(binRates(data["results/times"], 1.:T_sim, binsize=bin_size) .- setpoint)
            end
        end
    end

    ###############################################
    ### 4.g. Stimulation: deviation traces
    ###############################################
    t_stim = .5 * T_sim
    t_stim_end = 0.75 * T_sim                       # Stimulation offset (ms)
    s_end = (t_stim_end - t_stim) / 3_600_000.      # End of stimulation, relative to onset (hours)
    s_lo = (0.45 * T_sim - t_stim) / 3_600_000.     # Plot window start (hours)
    s_hi = (T_sim - t_stim) / 3_600_000.
    str_win = round(Int, (s_lo * 3_600_000. + t_stim) / dt_trace):n_trace
    sact_win = round(Int, (s_lo * 3_600_000. + t_stim) / bin_size):n_act
    s_tr = (collect(str_win) .* dt_trace .- t_stim) ./ 3_600_000.
    s_act = (collect(sact_win) .* bin_size .- t_stim) ./ 3_600_000.
    t_marks = (timesteps .* dt_trace .- t_stim) ./ 3_600_000.

    ax_stim_tr = Axis(g_stim[1, 1],
            ylabel=L"| y - y_T |\text{ (Hz)}", ylabelsize=labelsize*0.87, ylabelpadding=50,
            xticks=([0., 10., 20.], [L"0", L"10", L"20"]), xticklabelsize=ticklabelsize,
            yticks=([0., .4, .8], [L"0.0", L"0.4", L"0.8"]), yticklabelsize=ticklabelsize,
            limits=(s_lo, s_hi, -0.05, 0.9))
    #
    ax_stim_act = Axis(g_stim[2, 1],
            xlabel=L"\text{simulation time (h)}", xlabelsize=labelsize,
            ylabel=L"| r - y_T | \text{ (Hz)}", ylabelsize=labelsize*0.87, ylabelpadding=50,
            xticks=([0., 10., 20.], [L"0", L"10", L"20"]), xticklabelsize=ticklabelsize,
            yticks=([0., .5, 1.], [L"0.0", L"0.5", L"1.0"]), yticklabelsize=ticklabelsize,
            limits=(s_lo, s_hi, -0.05, 1.1))
    #
    for cnd in [2, 1], ex in eachindex(stim_idx)
        if cnd == 1
            if ex == 1
                col = color_ctr
            else
                col = color_ctr_dense
            end
        else
            if ex == 1
                col = color_nrm
            else
                col = color_nrm_dense
            end
        end
        lst = :solid
        lines!(ax_stim_tr, s_tr, vec(mean(dev_tr[cnd, ex, :, :], dims=2))[str_win], linewidth=linewidth*0.8, color=(col, 1.), linestyle=lst)
        lines!(ax_stim_act, s_act, vec(mean(dev_act[cnd, ex, :, :], dims=2))[sact_win], linewidth=linewidth*0.8, color=(col, 1.), linestyle=lst)
        # Add marks for timepoints
        tr_marks = timesteps
        m_tr = vec(mean(dev_tr[cnd, ex, :, :], dims=2))
        colors_scatt = fill((col, 1.), length(tr_marks))
        colors_scatt[findfirst(i->i==t_ref, tr_marks)] = (col_ref, 1.)
        scatter!(ax_stim_tr, t_marks, m_tr[tr_marks],
                marker=:circle, markersize=markersize*1.2, color=colors_scatt, strokecolor=:black, strokewidth=linewidth*.3)
        #
    end

    # Stimulation period drawn as a bar above the traces
    y_bar_tr = 0.84                                 # Bar height, sensor panel (data units)
    y_bar_act = 1.04                                # Bar height, activity panel (data units)
    for (ax, y_bar) in zip((ax_stim_tr, ax_stim_act), (y_bar_tr, y_bar_act))
        lines!(ax, [0., s_end], [y_bar, y_bar], linewidth=linewidth*2.5, color=:gray20)
    end
    text!(ax_stim_tr, 0.5*s_end, y_bar_tr, text=L"\text{stimulation}", offset=(0, 14), fontsize=textsize*.7, color=:gray20, align=(:center, :bottom))
    #
    linkxaxes!(ax_stim_tr, ax_stim_act)
    hidexdecorations!(ax_stim_tr, grid=false, ticks=false, label=true, ticklabels=true)
    rowgap!(g_stim, 1, Relative(0.04))

    ###############################################
    ### 4.f. Stimulation: weight correlation
    ###############################################
    plot_idx = eachindex(timesteps)
    xs_t = Float64[]
    vals_ctr = Float64[]
    vals_nrm = Float64[]
    for (pos, indx) in enumerate(plot_idx)
        append!(vals_ctr, cor_ctr[indx, :])
        append!(vals_nrm, cor_nrm[indx, :])
        append!(xs_t, fill(Float64(pos), length(sim_names)))
    end

    # Scaling vs no-scaling at each timepoint, paired by (ratio, seed)
    pvals = zeros(length(plot_idx))
    deltas = zeros(length(plot_idx))                    # Median paired difference
    ci_lo = zeros(length(plot_idx)); ci_hi = zeros(length(plot_idx))
    for (pos, indx) in enumerate(plot_idx)
        d = cor_ctr[indx, :] .- cor_nrm[indx, :]        # Paired differences
        deltas[pos] = median(d)
        if std(d) < 1e-12                               # Degenerate at the reference timepoint
            pvals[pos] = 1.; ci_lo[pos] = 0.; ci_hi[pos] = 0.
        else
            pvals[pos] = pvalue(SignedRankTest(d))
            ci_lo[pos], ci_hi[pos] = confint(SignedRankTest(d))
        end
    end
    y_pad = 0.012                                       # Gap between whisker and bracket (data units)

    ax_cor = Axis(g_cor[1, 1],
            xlabel=L"\text{simulation time points (h)}", xlabelsize=labelsize,
            ylabel=L"\text{weight correlation}", ylabelsize=labelsize, ylabelpadding=50,
            xticks=(1:length(plot_idx), [L"%$(round(t_hours[i] * 2)/2)" for i in plot_idx]), xticklabelsize=ticklabelsize,
            yticks=([.7, .8, .9, 1.], [L"0.7", L"0.8", L"0.9", L"1.0"]), yticklabelsize=ticklabelsize,
            limits=(nothing, nothing, 0.64, 1.05))
    #
    boxplot!(ax_cor, vcat(xs_t, xs_t), vcat(vals_ctr, vals_nrm),
            dodge=vcat(ones(Int, length(vals_ctr)), 2*ones(Int, length(vals_nrm))),
            width=0.5, show_outliers=false, markersize=markersize*0.8,
            color=vcat(fill(color_ctr, length(vals_ctr)), fill(color_nrm, length(vals_nrm))),
            whiskerwidth=whiskerwidth, whiskerlinewidth=linewidth*.8, medianlinewidth=linewidth*.8)
    #
    for (pos, indx) in enumerate(plot_idx)
        y_br = max(whiskTop(cor_ctr[indx, :]), whiskTop(cor_nrm[indx, :])) + y_pad
        lines!(ax_cor, [pos - 0.25, pos - 0.25, pos + 0.25, pos + 0.25],
                [y_br - 0.006, y_br, y_br, y_br - 0.006],
                linewidth=linewidth*.6, color=:gray20)
        text!(ax_cor, Float64(pos), y_br, text=plot_p(pvals[pos]), offset=(0, 6),
                fontsize=textsize*.8, color=:gray20, align=(:center, :bottom))
        #
    end
    #
    Legend(g_cor[1, 2],
        [[PolyElement(color=color_ctr), PolyElement(color=color_nrm)]],
        [[L"\text{w/ scaling}", L"\text{w/o scaling}"]],
        [L"\textbf{condition}"],
        orientation=:vertical, framevisible=false,
        labelsize=legendlabelsize*.9, titlesize=legendlabelsize*.9,
        patchsize=(linewidth*8, linewidth*8), nbanks=1,
        titleposition=:top, colgap=40,
        tellheight=false, tellwidth=false)
    #
    colsize!(g_cor, 2, Relative(0.3))

    ###########################################################################
    Label(g_traces[1, 1, TopLeft()], L"\textbf{a}",
            fontsize=subplotlabelsize,
            font=:bold,
            padding=(0, 250, 5, 0),
            halign=:right)
    #
    Label(g_sse[1, 1, TopLeft()], L"\textbf{b}",
            fontsize=subplotlabelsize,
            font=:bold,
            padding=(0, 280, 5, 0),
            halign=:right)
    #
    Label(g_over[1, 1, TopLeft()], L"\textbf{c}",
            fontsize=subplotlabelsize,
            font=:bold,
            padding=(0, 280, 5, 0),
            halign=:right)
    #
    Label(g_settle[1, 1, TopLeft()], L"\textbf{d}",
            fontsize=subplotlabelsize,
            font=:bold,
            padding=(0, 280, 5, 0),
            halign=:right)
    #
    Label(g_stim[1, 1, TopLeft()], L"\textbf{e}",
            fontsize=subplotlabelsize,
            font=:bold,
            padding=(0, 250, 5, 0),
            halign=:right)
    #
    Label(g_cor[1, 1, TopLeft()], L"\textbf{f}",
            fontsize=subplotlabelsize,
            font=:bold,
            padding=(0, 250, 5, 0),
            halign=:right)
    #

    rowgap!(fig.layout, 9, Relative(0.05))
    colgap!(fig.layout, 9, Relative(0.04))
    colgap!(fig.layout, 10, Relative(0.04))

    (!isdir(save_path)) && (mkpath(save_path))
    save(joinpath(save_path, string("figure_4.png")), fig)
end

####################################################################
####################################################################
####################################################################
# ___________ --- Figure 5 - Compartmentalisation --- ____________ #
####################################################################
####################################################################
####################################################################
function makeFigure5()
    fig = Figure(size=(4000, 2800), figure_padding=60)
    
    g_ecdf = fig[1:10, 1:11] = GridLayout()

    g_wass = fig[1:5, 12:23] = GridLayout()
    g_ranges = fig[6:10, 12:23] = GridLayout()

    g_legend = fig[1:4, 24:32] = GridLayout()
    g_cv_weights = fig[5:10, 24:32] = GridLayout()

    g_illus = fig[11:19, 1:10] = GridLayout()
    g_lesion = fig[11:19, 11:24] = GridLayout()
    g_controls = fig[11:17, 25:32] = GridLayout()
    g_legend2 = fig[18:19, 25:32] = GridLayout()
    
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
    ### 5.a. Compartments: ECDFs
    ###############################################
    data = joinpath(datadir(), "paper", "numeric_compartment_data")

    ###########################################################################
    # # --- Load model data ---
    data_folder = joinpath(data, "comp_rand")
    sim_names = readdir(data_folder)
    data_w = wload(datadir(data_folder, sim_names[1]))  # with low

    data_folder_w = joinpath(datadir(), "paper", "paper_compartments_competition_randomsize")
    sim_names_w = readdir(data_folder_w)
    data_w_full = wload(datadir(data_folder_w, sim_names_w[22]))  # with low

    # --- Load model data ---
    data_folder = joinpath(data, "no_comp_rand")
    sim_names = readdir(data_folder)
    data_wo = wload(datadir(data_folder, sim_names[1])) # without low

    data_folder_wo = joinpath(datadir(), "paper", "paper_compartments_randomsize")
    sim_names_wo = readdir(data_folder_wo)
    data_wo_full = wload(datadir(data_folder_wo, sim_names_wo[22]))  # without low

    # Discrete gradients of length 23
    comps = data_w["data/comps"]
    w_color = labramp(rdp_w_anchors, length(comps))     # w/ RDP: red, dark band
    wo_color = labramp(rdp_wo_anchors, length(comps))   # w/o RDP: teal, light band

    ecdf_w = data_w["data/ecdfs"]
    ecdf_wo = data_wo["data/ecdfs"]

    trace_w = data_w["data/traces"]
    trace_wo = data_wo["data/traces"]

    # Experimental distribution, normalised to unit mean
    σ2_exp = 0.0877 * log(10)^2
    w_vals = rand(LogNormal(-σ2_exp/2, sqrt(σ2_exp)), 1_000_000)
    wo_vals = w_vals

    Nsim = size(ecdf_w, 2)
    # Each timestep is 50 seconds
    x_bins = ((1:1000) .- 100.) .* 50. ./ 3_600.
    ex_comp = 22

    ax_ecdf_w = Axis(g_ecdf[1, 1],
            ylabel=L"\text{cumulative dist.}", ylabelsize=labelsize,
            xticklabelsize=ticklabelsize, yticklabelsize=ticklabelsize, ylabelpadding=30,
            yticks=([0., .5, 1.], [L"0", L"0.5", L"1.0"]),
            limits=(0.99e-8, .5, -0.01, 1.01),
            xscale=log10)
    #
    for c in 1:length(comps)
        ecdfplot!(ax_ecdf_w, ecdf_w[:, c] ./ mean(ecdf_w[:, c]), color=w_color[c], linewidth=linewidth)
    end
    ecdfplot!(ax_ecdf_w, w_vals, color=(:black, 1.), linewidth=linewidth*1.2)
    ax_trace_w = Axis(g_ecdf[1, 1],
            halign=0.3, valign=0.8, width=Relative(0.45), height=Relative(0.5),
            xticklabelsize=ticklabelsize*.9, yticklabelsize=ticklabelsize*.9,
            xlabel=L"\text{sim. time (h)}", xlabelsize=labelsize*.9,
            ylabel=L"\text{activity (Hz)}", ylabelsize=labelsize*.9,
            xticks=([0., 2., 4., 6.], [L"0", L"2", L"4", L"6"]),
            yticks=([3., 50., 100., 150.], [L"\textbf{3}", L"50", L"100", L"150"]),
            limits=(-.9, 6.2, 0., 160.))
    
    vspan!(ax_trace_w, -2., 0., ymin=0., ymax=1., color=(:gray, .15))
    text!(ax_trace_w, 0., 10., text=L"\text{no STDP}", rotation=.5*π, fontsize=textsize*.8, color=:gray20)
    for sim in 1:Nsim
        lines!(ax_trace_w, x_bins, trace_w[:, sim], color=w_color[sim], linewidth=linewidth)
    end
    hlines!(ax_trace_w, 3, linestyle=:dash, linewidth=linewidth, color=(:gray, 1.))

    ax_ecdf_wo = Axis(g_ecdf[2, 1], xlabel=L"\text{synaptic size (a.u.)}", xlabelsize=labelsize,
            ylabel=L"\text{cumulative dist.}", ylabelsize=labelsize, ylabelpadding=30,
            xticklabelsize=ticklabelsize, yticklabelsize=ticklabelsize, xscale=log10,
            xticks=([1e-5, 1e-3, 1e-1, 1e1], [L"10^{-5}", L"10^{-3}", L"10^{-1}", L"10^{1}"]),
            yticks=([0., .5, 1.], [L"0", L"0.5", L"1.0"]),
            limits=(8.e-6, 20., -0.01, 1.01))
    #
    for c in 1:length(comps)
        ecdfplot!(ax_ecdf_wo, ecdf_wo[:, c] ./ mean(ecdf_wo[:, c]), color=wo_color[c], linewidth=linewidth, label=L"\text{w/o}")
    end
    ecdfplot!(ax_ecdf_wo, wo_vals, color=(:black, 1.), linewidth=linewidth*1.2)    
    ax_trace_wo = Axis(g_ecdf[2, 1], 
            halign=0.3, valign=0.8, width=Relative(0.45), height=Relative(0.5),
            xlabel=L"\text{sim. time (h)}", xlabelsize=labelsize*.9,
            ylabel=L"\text{activity (Hz)}", ylabelsize=labelsize*.9,
            xticklabelsize=ticklabelsize*.9, yticklabelsize=ticklabelsize*.9,
            xticks=([0., 2., 4., 6.], [L"0", L"2", L"4", L"6"]),
            yticks=([3., 50., 100., 150.], [L"\textbf{3}", L"50", L"100", L"150"]),
            limits=(-.9, 6.2, 0., 160.))
    #
    vspan!(ax_trace_wo, -2., 0., ymin=0., ymax=1., color=(:gray, .15))
    text!(ax_trace_wo, 0., 8., text=L"\text{no STDP}", rotation=.5*π, fontsize=textsize*.8, color=:gray20)
    for sim in 1:Nsim
        lines!(ax_trace_wo, x_bins, trace_wo[:, sim], color=wo_color[sim], linewidth=linewidth)
    end
    hlines!(ax_trace_wo, 3, linestyle=:dash, linewidth=linewidth, color=(:gray, 1.))

    linkxaxes!(ax_ecdf_w, ax_ecdf_wo)
    hidexdecorations!(ax_ecdf_w, grid=false, ticks=false, label=true, ticklabels=true)
    translate!(ax_trace_w.scene, 0, 0, 100)
    translate!(ax_trace_wo.scene, 0, 0, 100)
    translate!(ax_trace_w.blockscene, 0, 0, 100)
    translate!(ax_trace_wo.blockscene, 0, 0, 100)
    rowgap!(g_ecdf, 1, Relative(-0.1))

    ###############################################
    ### 5.b. Compartments: Wasserstein
    ###############################################
    w1_w = data_w["data/wasserstein-1"]
    w2_w = data_w["data/wasserstein-2"]

    w1_wo = data_wo["data/wasserstein-1"]
    w2_wo = data_wo["data/wasserstein-2"]
    x_vals = copy(comps)

    ax_wass = Axis(g_wass[2, 1], xlabel=L"\text{# compartments}", xlabelsize=labelsize, ylabelpadding=20,
            ylabel=L"\text{cdf distance (a.u.)}", ylabelsize=labelsize, xscale=log10,
            xticklabelsize=ticklabelsize, yticklabelsize=ticklabelsize,
            xticks=([1, 10, 100, 1000], [L"10^0", L"10^1", L"10^2", L"10^3"]),
            yticks=([0., 0.5, 1, 1.5, 2, 2.5, 3.], [L"0.0", L"0.5", L"1.0", L"1.5", L"2.0", L"2.5", L"3.0"]),
            limits=(nothing, nothing, -0.05, 2.6))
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
        nbanks=1, valign=1.3,
        halign=.95,
        colgap=30, rowgap=30,
        padding=(20, 20, 20, 20),
        tellheight=false,
        tellwidth=false
    )
    rowsize!(g_wass, 1, Relative(0.05))
    rowgap!(g_wass, 1, Relative(-0.05))

    ###############################################
    ### 5.c. Compartments: cv of synaptic weights
    ###############################################
    n_first = 2         # Synapses in the smallest compartment
    skew = 2.           # Growth exponent of the compartment sizes
    Ne = 10_000         # Excitatory inputs

    # Index range of compartment c, for a layout with C compartments
    compRange(c, C) = begin
        rem_syn = Ne - n_first * C
        lo = n_first * (c - 1) + round(Int, rem_syn * ((c - 1) / C)^skew) + 1
        hi = n_first * c + round(Int, rem_syn * (c / C)^skew)
        lo:hi
    end

    # Mean CV across compartments of a given size, one series per compartment count
    sizes_w = Vector{Vector{Int}}(undef, length(comps))
    cvs_w = Vector{Vector{Float64}}(undef, length(comps))
    sizes_wo = Vector{Vector{Int}}(undef, length(comps))
    cvs_wo = Vector{Vector{Float64}}(undef, length(comps))
    
    # 95th percentile of synaptic size per compartment
    q95_w = Vector{Vector{Float64}}(undef, length(comps))
    q95_wo = Vector{Vector{Float64}}(undef, length(comps))

    for (ci, C) in enumerate(comps)
        data_w_full = wload(datadir(data_folder_w, sim_names_w[ci]))
        w = data_w_full["results/weights"][1:10_000]           # Final weights, w/ capacity limit
        data_wo_full = wload(datadir(data_folder_wo, sim_names_wo[ci]))
        wo = data_wo_full["results/weights"][1:10_000]         # Final weights, w/o capacity limit
        sizes_w[ci] = [length(compRange(c, C)) for c in 1:C]
        cvs_w[ci] = [std(w[compRange(c, C)]) / mean(w[compRange(c, C)]) for c in 1:C]
        sizes_wo[ci] = sizes_w[ci]
        cvs_wo[ci] = [std(wo[compRange(c, C)]) / mean(wo[compRange(c, C)]) for c in 1:C]
        q95_w[ci] = [quantile(w[compRange(c, C)], 0.95) / mean(w) for c in 1:C]
        q95_wo[ci] = [quantile(wo[compRange(c, C)], 0.95) / mean(wo) for c in 1:C]
    end

    ax_ranges = Axis(g_ranges[1, 1],
            xlabel=L"\text{\# compartments}", xlabelsize=labelsize,
            ylabel=L"\text{compartment size}", ylabelsize=labelsize, ylabelpadding=30,
            xticks=([1, 10, 100, 1000], [L"10^0", L"10^1", L"10^2", L"10^3"]),
            yticks=([1, 10, 100, 1_000, 10_000], [L"10^0", L"10^1", L"10^2", L"10^3", L"10^4"]),
            xticklabelsize=ticklabelsize, yticklabelsize=ticklabelsize,
            xscale=log10, yscale=log10,
            limits=(0.9, 4500., 0.999, 11_000.))
    #
    for ci in eachindex(comps)
        y_lo, y_hi = minimum(sizes_w[ci]), maximum(sizes_w[ci])
        x_tick = comps[ci] * 0.06                   # Half-width of the end ticks, scaled for the log axis
        lines!(ax_ranges, [comps[ci], comps[ci]], [y_lo, y_hi], linewidth=linewidth*1.1, color=w_color[ci])
        lines!(ax_ranges, [comps[ci] - x_tick, comps[ci] + x_tick], [y_lo, y_lo], linewidth=linewidth*.8, color=:black)
        lines!(ax_ranges, [comps[ci] - x_tick, comps[ci] + x_tick], [y_hi, y_hi], linewidth=linewidth*.8, color=:black)
    end

    linkxaxes!(ax_ranges, ax_wass)
    hidexdecorations!(ax_wass, grid=false, ticks=false, label=true, ticklabels=false)

    ###############################################
    ### 5.c. Compartments: cv of synaptic weights
    ###############################################

    ax_cv_w = Axis(g_cv_weights[1, 1], xscale=log10,
            ylabel=L"\text{CV}", ylabelsize=labelsize, ylabelpadding=30,
            xticklabelsize=ticklabelsize, yticklabelsize=ticklabelsize,
            yticks=([0., 1., 2., 3., 4.], [L"0", L"1", L"2", L"3", L"4"]),
            xticks=([1, 10, 100, 1000, 10_000], [L"10^0", L"10^1", L"10^2", L"10^3", L"10^4"]))
    #
    for ci in eachindex(comps)
        scatter!(ax_cv_w, sizes_wo[ci], cvs_wo[ci], color=wo_color[ci], markersize=markersize*.4)
        scatter!(ax_cv_w, sizes_w[ci], cvs_w[ci], color=w_color[ci], markersize=markersize*.4)
    end

    ax_cv_wo = Axis(g_cv_weights[2, 1],
            xlabel=L"\text{compartment size}", xlabelsize=labelsize, xscale=log10,
            ylabel=L"95\text{th pct. (a.u.)}", ylabelsize=labelsize*.9, ylabelpadding=30,
            xticklabelsize=ticklabelsize, yticklabelsize=ticklabelsize,
            yticks=([2., 4., 6.], [L"2", L"4", L"6"]),
            xticks=([1, 10, 100, 1000, 10_000], [L"10^0", L"10^1", L"10^2", L"10^3", L"10^4"]),
            limits=(nothing, nothing, .5, 7.4))
    #
    for ci in eachindex(comps)
        scatter!(ax_cv_wo, sizes_wo[ci], q95_wo[ci], color=wo_color[ci], markersize=markersize*.4)
        scatter!(ax_cv_wo, sizes_w[ci], q95_w[ci], color=w_color[ci], markersize=markersize*.4)
    end
    hidexdecorations!(ax_cv_w, grid=false, ticks=false, label=true, ticklabels=true)
    
    ###############################################
    ### 5.e. Compartments: Lesion - illustration
    ###############################################
    img_illus = load(assetpath(joinpath(datadir(), "model_illustration/figure_5D.png")))

    ax_illus = Axis(g_illus[1, 1], aspect=DataAspect(),
                xautolimitmargin = (0, 0),
                yautolimitmargin = (0, 0))
    image!(ax_illus, rotr90(img_illus))

    hidespines!(ax_illus)
    hidedecorations!(ax_illus)

    ###############################################
    ### 5.f. Compartments: Lesion
    ###############################################
    data = joinpath(datadir(), "paper", "paper_lesion")

    ###########################################################################
    # --- Load model data ---
    data_folder = joinpath(data, "prune_1000")
    sim_names = readdir(data_folder)
    data_les = wload(datadir(data_folder, sim_names[1]))

    Ne = 10_000
    lay = [1:(Ne÷3), (Ne÷3 + 1):(2*(Ne÷3)), (2*(Ne÷3) + 1):Ne]   # OML, IML, DG (leftovers to DG)

    # Prune with 100 compartments
    oml_pre_les = data_les["trackers/weights"][lay[1], 400];
    iml_pre_les = data_les["trackers/weights"][lay[2], 400];
    dg_pre_les = data_les["trackers/weights"][lay[3], 400];

    oml_post_les = filter(i->i>0, data_les["trackers/weights"][lay[1], end]);
    iml_post_les = data_les["trackers/weights"][lay[2], end];
    dg_post_les = data_les["trackers/weights"][lay[3], end];

    data_pre_les = vcat(oml_pre_les, iml_pre_les, dg_pre_les);
    data_post_les = vcat(oml_post_les, iml_post_les, dg_post_les);


    w_ref = mean(data_pre_les)                      # Pre-lesion mean, all layers
    oml_pre_les ./= w_ref;  iml_pre_les ./= w_ref;  dg_pre_les ./= w_ref
    oml_post_les ./= w_ref; iml_post_les ./= w_ref; dg_post_les ./= w_ref
    data_pre_les = vcat(oml_pre_les, iml_pre_les, dg_pre_les);
    data_post_les = vcat(oml_post_les, iml_post_les, dg_post_les);

    # Violin/box plot
    p_oml_les = pvalue(MannWhitneyUTest(oml_pre_les, oml_post_les))
    p_iml_les = pvalue(MannWhitneyUTest(iml_pre_les, iml_post_les))
    p_dg_les = pvalue(MannWhitneyUTest(dg_pre_les, dg_post_les))

    @info p_oml_les, p_iml_les, p_dg_les

    ax_les_les = Axis(g_lesion[1, 1], #aspect=AxisAspect(1.3),
            ylabel=L"\text{synaptic size (a.u.)}", ylabelsize=labelsize, ylabelpadding=30,
            xlabel=L"\text{molecular layer}", xlabelsize=labelsize,
            xticklabelsize=ticklabelsize, yticklabelsize=ticklabelsize,
            xticks=([1, 2, 3], [L"\text{OML}", L"\text{IML}", L"\text{DG}"]),
            yticks=([0., 1., 2., 3., 4., 5.], [L"0", L"1", L"2", L"3", L"4", L"5"]),
            limits=(0.5, 3.5, -0.5, 5.5))
    #
    violin!(ax_les_les, vcat(0.8 * ones(length(oml_pre_les)), 1.8*ones(length(iml_pre_les)), 2.8*ones(length(dg_pre_les))), data_pre_les, color=col_pre, width=0.5)
    violin!(ax_les_les, vcat(1.2 * ones(length(oml_post_les)), 2.2*ones(length(iml_post_les)), 3.2*ones(length(dg_post_les))), data_post_les, color=col_post, width=0.5)
    boxplot!(ax_les_les, vcat(0.8 * ones(length(oml_pre_les)), 1.8*ones(length(iml_pre_les)), 2.8*ones(length(dg_pre_les))), data_pre_les, color=(col_pre, 0.), strokewidth=linewidth*.7, whiskerlinewidth=linewidth*.7, medianlinewidth=linewidth*.7, show_outliers=false, width=0.2)
    boxplot!(ax_les_les, vcat(1.2 * ones(length(oml_post_les)), 2.2*ones(length(iml_post_les)), 3.2*ones(length(dg_post_les))), data_post_les, color=(col_post, 0.), strokecolor=:black, whiskercolor=:black, mediancolor=:black, strokewidth=linewidth*.7, whiskerlinewidth=linewidth*.7, medianlinewidth=linewidth*.7, show_outliers=false, width=0.2)
    scatter!(ax_les_les, [0.], [-1.], marker=:rect, markersize=markersize*1.5, color=col_pre, label=L"\text{pre}\text{-}\text{lesion}")
    scatter!(ax_les_les, [0.], [-1.], marker=:rect, markersize=markersize*1.5, color=col_post, label=L"\text{post}\text{-}\text{lesion}")
    # Make lines with significance above the violins
    hlines!(ax_les_les, [4.5, 4.5, 4.5], xmin=[0.11, .44, .769], xmax=[.222, .555, .89], color=:black, linewidth=linewidth*.65)
    text!(ax_les_les, [1, 2, 3], [4.5, 4.6, 4.6], text=[plot_p(p_oml_les), plot_p(p_iml_les), plot_p(p_dg_les)], align=(:center, :bottom), color=:black, fontsize=textsize*.8)
    axislegend(ax_les_les, position=(.99, .99), colgap=40, labelsize=legendlabelsize, patchsize=(linewidth*10, linewidth*10), merge=true, nbanks=2)

    ###############################################
    ### 5.f. Compartments: Lesion - controls
    ###############################################
    # --- Load model data ---
    data_folder = joinpath(data, "control")
    sim_names = readdir(data_folder)
    data_ctr = wload(datadir(data_folder, sim_names[1]))

    data_folder = joinpath(data, "prune_1")
    sim_names = readdir(data_folder)
    data_one = wload(datadir(data_folder, sim_names[1]))

    # No pruning
    oml_pre_ctr_mu = mean(data_ctr["trackers/weights"][lay[1], 400]);
    iml_pre_ctr_mu = mean(data_ctr["trackers/weights"][lay[2], 400]);
    dg_pre_ctr_mu = mean(data_ctr["trackers/weights"][lay[3], 400]);

    oml_post_ctr_mu = mean(data_ctr["trackers/weights"][lay[1], end]);
    iml_post_ctr_mu = mean(data_ctr["trackers/weights"][lay[2], end]);
    dg_post_ctr_mu = mean(data_ctr["trackers/weights"][lay[3], end]);

    # Prune with 1 compartment
    oml_pre_one_mu = mean(data_one["trackers/weights"][lay[1], 400]);
    iml_pre_one_mu = mean(data_one["trackers/weights"][lay[2], 400]);
    dg_pre_one_mu = mean(data_one["trackers/weights"][lay[3], 400]);

    oml_post_one_mu = mean(data_one["trackers/weights"][lay[1], end]);
    iml_post_one_mu = mean(data_one["trackers/weights"][lay[2], end]);
    dg_post_one_mu = mean(data_one["trackers/weights"][lay[3], end]);

    # Prepare data
    plot_data_ctr = [oml_pre_ctr_mu oml_post_ctr_mu;
                     iml_pre_ctr_mu iml_post_ctr_mu;
                     dg_pre_ctr_mu dg_post_ctr_mu]
    #
    plot_data_one = [oml_pre_one_mu oml_post_one_mu;
                     iml_pre_one_mu iml_post_one_mu;
                     dg_pre_one_mu dg_post_one_mu]
    #
    colors = [col_noprune, col_single]          # [control, one]
    markers = [:circle, :rect, :utriangle]      # [OML, IML, DG]

    # normalize to pre-lesion mean
    plot_data_ctr = plot_data_ctr ./ plot_data_ctr[:, 1]
    plot_data_one = plot_data_one ./ plot_data_one[:, 1]
    
    ax_ctr_one = Axis(g_controls[1, 1], aspect=AxisAspect(.8), xlabel=L"\text{time relative to lesion}", xlabelsize=labelsize,
            ylabel=L"\text{mean size (a.u.)}", ylabelsize=labelsize,
            xticklabelsize=labelsize, yticklabelsize=ticklabelsize,
            xticks=([1, 2], [L"\text{pre}", L"\text{post}"]), ylabelpadding=40,
            yticks=([.8, 1., 1.2, 1.4], [L"0.8", L"1.0", L"1.2", L"1.4"]),
            limits=(0.7, 2.3, .75, 1.45))
    #
    for cat in 1:3
        lines!(ax_ctr_one, [1, 2], plot_data_one[cat, :], color=colors[2], linewidth=linewidth)
        scatter!(ax_ctr_one, [1, 2], plot_data_one[cat, :], color=colors[2], marker=markers[cat], markersize=markersize*2.)
    end
    
    ax_ctr = Axis(g_controls[1, 1], yaxisposition=:right, aspect=AxisAspect(.8),
            ylabel=L"\text{mean size (a.u.)}", ylabelsize=labelsize,
            xticklabelsize=labelsize, yticklabelsize=ticklabelsize,
            xticks=([1, 2], [L"\text{pre}", L"\text{post}"]), ylabelpadding=40,
            yticks=([1., 1.01, 1.02], [L"1.0", L"1.01", L"1.02"]),
            limits=(0.7, 2.3, .993, 1.025))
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
    ### 5.a-c. Legend
    ###############################################
    labels_leg = [L"%$(x)" for x in x_vals]
    minorcbticks = collect(range(0, 1, length=length(x_vals)))
    # tick_indices = [1, 5, 10, 14, 19, 23]
    tick_indices = [1, 5, 10, 15, 21, 26]
    Colorbar(g_legend[2, 1],
        colormap=w_color,
        minorticks=minorcbticks, minorticksvisible=true,
        ticks=(minorcbticks[tick_indices], labels_leg[tick_indices]),
        ticklabelsize=ticklabelsize,
        label=L"\textbf{with RDP}", labelsize=labelsize*.9,
        vertical=false, size=colorbarsize,
        tellwidth=false, tellheight=false, width=Relative(.85)
    )
    Colorbar(g_legend[3, 1],
        colormap=wo_color,
        minorticks=minorcbticks, minorticksvisible=true,
        ticks=(minorcbticks[tick_indices], labels_leg[tick_indices]),
        ticklabelsize=ticklabelsize,
        label=L"\textbf{without RDP}", labelsize=labelsize*.9,
        vertical=false, size=colorbarsize,
        tellwidth=false, tellheight=false, width=Relative(.85)
    )
    Label(g_legend[4, 1], text=L"\text{# of compartments}", fontsize=labelsize, tellwidth=false, tellheight=false)
    rowgap!(g_legend, 1, Relative(-0.3))
    rowgap!(g_legend, 2, Relative(0.5))
    rowgap!(g_legend, 3, Relative(0.7))
    rowsize!(g_legend, 1, Relative(0.001))
    
    ###############################################
    ### 5.f. Legend
    ###############################################
    color_elem = [MarkerElement(marker=:circle, color=col_noprune, strokecolor=:transparent, markersize=markersize*2.),
                  MarkerElement(marker=:circle, color=col_single, strokecolor=:transparent, markersize=markersize*2.)]
    #
    shape_elem = [MarkerElement(marker=:circle, color=(:gray20, 1), strokecolor=:transparent, markersize=markersize*2.),
                  MarkerElement(marker=:rect, color=(:gray20, 1), strokecolor=:transparent, markersize=markersize*2.),
                  MarkerElement(marker=:utriangle, color=(:gray20, 1), strokecolor=:transparent, markersize=markersize*2.)]
    #
    Legend(g_legend2[1, 1],
        [color_elem],
        [[L"\text{no pruning}", L"\text{single compartment}"]],
        [L"\textbf{control case}"],
        orientation=:vertical,
        labelsize=legendlabelsize,
        titleposition=:top, titlesize=labelsize, titlevalign=:top,
        patchsize=(linewidth*8, linewidth*8),
        nbanks=2, framevisible=false,
        # valign=1.5, halign=.15,
        colgap=30, rowgap=30,
        groupgap=50,
        padding=(20, 20, 20, 30),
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
        padding=(20, 20, 20, 140),
        tellheight=false,
        tellwidth=false
    )
    rowgap!(g_legend2, 1, Relative(-0.05))

    ###########################################################################
    # Add subplot labels
    Label(g_ecdf[1, 1, TopLeft()], L"\textbf{a}",
        fontsize=subplotlabelsize,
        font=:bold,
        padding=(0, 200, 5, 0),
        halign=:right)
    #
    Label(g_wass[1, 1, TopLeft()], L"\textbf{b}",
        fontsize=subplotlabelsize,
        font=:bold,
        padding=(0, 200, 5, 0),
        halign=:right)
    #
    Label(g_ranges[1, 1, TopLeft()], L"\textbf{c}",
        fontsize=subplotlabelsize,
        font=:bold,
        padding=(0, 200, 5, 0),
        halign=:right)
    #
    Label(g_cv_weights[1, 1, TopLeft()], L"\textbf{d}",
        fontsize=subplotlabelsize,
        font=:bold,
        padding=(0, 100, 5, 0),
        halign=:right)
    #
    Label(g_illus[1, 1, TopLeft()], L"\textbf{e}",
        fontsize=subplotlabelsize,
        font=:bold,
        padding=(0, 150, 5, 0),
        halign=:right)
    #
    Label(g_lesion[1, 1, TopLeft()], L"\textbf{f}",
        fontsize=subplotlabelsize,
        font=:bold,
        padding=(0, 180, 5, 0),
        halign=:right)
    #
    Label(g_controls[1, 1, TopLeft()], L"\textbf{g}",
        fontsize=subplotlabelsize,
        font=:bold,
        padding=(0, 200, 5, 0),
        halign=:right)
    #
    colsize!(fig.layout, 24, Relative(0.001))
    # Row gaps
    rowgap!(fig.layout, 5, Relative(0.001))
    rowgap!(fig.layout, 10, Relative(0.08))
    rowgap!(fig.layout, 17, Relative(0.02))
    # Column gaps
    colgap!(fig.layout, 10, Relative(0.025))
    colgap!(fig.layout, 11, Relative(0.025))
    colgap!(fig.layout, 23, Relative(0.025))
    colgap!(fig.layout, 24, Relative(0.025))

    (!isdir(save_path)) && (mkpath(save_path))
    save(joinpath(save_path, string("figure_5.png")), fig)
end

####################################################################
####################################################################
####################################################################
# ________ --- Supplementary (Metaplasticity / BCM) --- __________ #
####################################################################
####################################################################
####################################################################
function makeSuppl_meta()
    fig = Figure(size=(2280, 1520), figure_padding=50)

    g_meta = fig[1, 1] = GridLayout()

    # Define text size parameters
    labelsize = 42
    ticklabelsize = 36
    legendlabelsize = 42

    # Define style parameters
    markersize = 18
    linewidth = 4

    ###############################################
    ### S.a. Metaplasticity / BCM theory
    ###############################################
    I = 0.:0.01:2.                                  # Postsynaptic activity (a.u.)
    θ = 1.                                          # BCM modification threshold
    x_val = 1.                                      # Presynaptic activity
    y_est = [.5, 1., 1.5]                           # Sensor estimates: below, at, above set-point
    y_tar = 1.                                      # Homeostatic set-point

    dW = [1 - y / y_tar for y in y_est]             # Homeostatic term 1 - y/y_T, one per case
    dw = [(x_val * (i - θ) + j) for i in I, j in dW]    # dim1: activity, dim2: case

    # Map weight change to colour (blue = LTD, red = LTP)
    cs = cgrad(:coolwarm, 256, categorical=false);
    color_per_dw(x) = get(cs, .5 + .5 * tanh(x))

    ax_meta = Axis(g_meta[1, 1], #aspect=AxisAspect(1.9),
            xlabel=L"\text{postsynaptic activity}", xlabelsize=labelsize,
            ylabel=L"\text{raw weight change}", ylabelsize=labelsize,
            xticks=([0.25, .625, 1., 1.375, 1.75], [L"\text{decreased}", L"\longleftarrow", L"\text{baseline}", L"\longrightarrow", L"\text{increased}"]),
            yticks=([minimum(tanh.(dw)) * .53, maximum(tanh.(dw)) * .6], [L"\text{LTD}", L"\text{LTP}"]),
            xticklabelsize=ticklabelsize, yticklabelsize=ticklabelsize, yticklabelrotation=π/2,
            xminorticks=[1.], xminorticksvisible=true, xminorticksize=5,
            xticksvisible=false, xticklabelpad=10, xgridvisible=false,
            yminorticks=[0.], yminorticksvisible=true, yminorticksize=5, yticklabelalign=(:center, :center),
            yticksvisible=false, yticklabelpad=40, ygridvisible=false,
            limits=(0., 2., minimum(tanh.(dw)), maximum(tanh.(dw))))
    #
    markers_meta = [:utriangle, :circle, :dtriangle]
    for k in eachindex(y_est)
        lines!(ax_meta, I, tanh.(dw[:, k]), color=meta_cols[k], linewidth=linewidth)
        scatter!(ax_meta, I[1:30:end], tanh.(dw[1:30:end, k]), color=meta_cols[k],
                marker=markers_meta[k], markersize=markersize)
    end
    hlines!(ax_meta, 0., linestyle=(:dash, 10), color=:black, linewidth=linewidth)
    vlines!(ax_meta, θ, linestyle=(:dot, 5), color=:gray, linewidth=linewidth)
    #
    Legend(g_meta[1, 1],
        [MarkerElement(marker=m, markersize=markersize, color=c) for (m, c) in zip(markers_meta, meta_cols)],
        [L"\text{upscaling}", L"\text{steady state}", L"\text{downscaling}"],
        orientation=:horizontal, framevisible=false,
        valign=.95, halign=.05,
        labelsize=legendlabelsize, titlesize=legendlabelsize,
        patchsize=(linewidth*8, linewidth*8), nbanks=3,
        tellheight=false, tellwidth=false)
    #

    (!isdir(save_path)) && (mkpath(save_path))
    save(joinpath(save_path, string("suppl_meta.png")), fig)
end

####################################################################
####################################################################
####################################################################
# ____ --- Supplementary (Incomplete pruning: violins) --- _______ #
####################################################################
####################################################################
####################################################################
function makeSuppl_pruneDist()
    fig = Figure(size=(2280, 2280), figure_padding=50)

    g_dist = fig[1, 1] = GridLayout()

    # Define text size parameters
    labelsize = 42
    ticklabelsize = 28
    legendlabelsize = 38

    # Define style parameters
    markersize = 18
    linewidth = 4

    ###############################################
    ### S.a. Load data and locate the lesion
    ###############################################
    Ne = 10_000                                     # Excitatory inputs
    lay = [1:(Ne÷3), (Ne÷3 + 1):(2*(Ne÷3)), (2*(Ne÷3) + 1):Ne]   # OML, IML, DG
    w_floor = 1e-7                                  # Below this a synapse counts as pruned
    t_lesion_frac = 0.4                             # Lesion onset, as a fraction of the simulation
    fracs = 0.:.1:1.                                # Pruned fractions shown, every 10%

    data = joinpath(datadir(), "paper", "paper_lesion")
    data_folder = joinpath(data, "prune_1000")

    sim_names = readdir(data_folder)
    data_les = wload(datadir(data_folder, sim_names[1]))

    w_tr = data_les["trackers/weights"]
    n_tr = size(w_tr, 2)
    t_les = round(Int, t_lesion_frac * n_tr)
    t_idx = [min(n_tr, round(Int, t_les + f * (n_tr - t_les))) for f in collect(fracs)]

    w_ref = mean(filter(i -> i > w_floor, w_tr[1:Ne, t_les]))    # Pre-lesion mean, all layers

    colors_lay = cols_layers                                         # OML, IML, DG (palette)
    lay_names = [L"\text{OML}", L"\text{IML}", L"\text{DG}"]

    ###############################################
    ### S.b. Distributions at successive pruned fractions
    ###############################################
    axes_dist = Axis[]
    for l in 1:3
        ax = Axis(g_dist[l, 1],
                ylabel=L"\text{size (rel.)}", ylabelsize=labelsize, ylabelpadding=20,
                xticks=(1:length(fracs), [L"%$(round(Int, 100f))" for f in fracs]),
                xlabel=(l == 3) ? L"\text{targeted synapses pruned (\%)}" : "", xlabelsize=labelsize,
                xticklabelsize=ticklabelsize, yticklabelsize=ticklabelsize)
        #
        xs = Float64[];  vals = Float64[]
        for (p, k) in enumerate(t_idx)
            v = filter(i -> i > 0., w_tr[lay[l], k]) ./ w_ref
            append!(vals, v)
            append!(xs, fill(Float64(p), length(v)))
        end
        boxplot!(ax, xs, vals, color=colors_lay[l],
                strokewidth=linewidth*.7, whiskerlinewidth=linewidth*.7,
                medianlinewidth=linewidth*.7, width=0.6,
                show_outliers=true, markersize=markersize*.25,
                outliercolor=(colors_lay[l], .35))
        #
        text!(ax, length(fracs) + .4, 6., text=lay_names[l], align=(:right, :bottom), fontsize=legendlabelsize)
        push!(axes_dist, ax)
    end
    #
    linkaxes!(axes_dist...)
    for l in 1:2
        hidexdecorations!(axes_dist[l], grid=false, ticks=false, label=true, ticklabels=true)
    end
    rowgap!(g_dist, 1, Relative(0.02))
    rowgap!(g_dist, 2, Relative(0.02))

    (!isdir(save_path)) && (mkpath(save_path))
    save(joinpath(save_path, string("suppl_prune_dist.png")), fig)
end

####################################################################
####################################################################
####################################################################
# ____ --- Supplementary (Laurent approximation error) --- _______ #
####################################################################
####################################################################
####################################################################
function makeSuppl_approx()
    fig = Figure(size=(900, 900), figure_padding=30)

    g_error = fig[1, 1] = GridLayout()

    # Define text size parameters
    labelsize = 32
    ticklabelsize = 22
    legendlabelsize = 29
    subplotlabelsize = 32

    # Define style parameters
    colorbarsize = 22
    linewidth = 4

    ###############################################
    ### S.a. Exact and approximate scaling timescale
    ###############################################
    f_exct(t, τ_s, τ_y, w_max) = (τ_s * w_max * t)/(τ_y * (exp(-t/τ_y) - 1) + t)
    f_aprx(t, τ_s, τ_y, w_max) = (2 * τ_s * τ_y * w_max)/t + (2 * τ_s * w_max)/3
    error(t, τ_s, τ_y, w_max) = f_exct(t, τ_s, τ_y, w_max) - f_aprx(t, τ_s, τ_y, w_max)

    w_max = 2.                                      # Maximum resource pool
    τ_s = 2.                                        # Example regulator timescale (h)
    τ_y = 1.                                        # Example sensor timescale (h)
    dt = .01
    tspan = 0.:dt:16.1

    error_measure = zeros(length(tspan))
    for (tti, ttv) in enumerate(tspan[2:end])
        error_measure[tti+1] = error(ttv, τ_s, τ_y, w_max)
    end
    error_measure[isnan.(error_measure)] .= 0

    ax_laurent = Axis(g_error[2, 1:2],
            xlabel=L"\text{time, } t \text{ (h)}", xlabelsize=labelsize,
            ylabel=L"\tau_s \text{ (h)}", ylabelsize=labelsize,
            xticks=([0, 3*τ_y, 5, 10, 15], [L"0", L"3\tau_y", L"5", L"10", L"15"]),
            yticks=([5, 15], [L"5", L"15"]),
            xticklabelsize=ticklabelsize, yticklabelsize=ticklabelsize,
            limits=(0., 16.1, 0.3, 20.3))
    #
    lines!(ax_laurent, tspan, f_exct.(tspan, τ_s, τ_y, w_max), linewidth=linewidth, color=col_exact, label=L"\text{exact}")
    lines!(ax_laurent, tspan, f_aprx.(tspan, τ_s, τ_y, w_max), linewidth=linewidth, color=col_approx, label=L"\text{approx}")
    vlines!(ax_laurent, 3*τ_y, linewidth=linewidth, color=:gray, linestyle=:dash)
    #
    ax_laurent_error = Axis(g_error[2, 1:2],
            ylabel=L"\text{error, }\epsilon \text{ (h)}", ylabelsize=labelsize, ylabelcolor=col_err,
            yaxisposition=:right,
            yticks=([0, .5, 1], [L"0", L"0.5", L"1"]), yticklabelcolor=col_err,
            yticklabelsize=ticklabelsize, limits=(0., 16.1, 0., maximum(error_measure)))
    #
    lines!(ax_laurent_error, tspan, error_measure, linewidth=linewidth, linestyle=:dash, color=col_err)
    #
    axislegend(ax_laurent, position=(.99, .9), framevisible=false, labelsize=legendlabelsize*.95,
            patchsize=(linewidth*10, linewidth*10), orientation=:horizontal)
    hidespines!(ax_laurent_error)
    hidexdecorations!(ax_laurent_error)
    hideydecorations!(ax_laurent_error, grid=true, ticks=false, label=false, ticklabels=false)

    ###############################################
    ### S.b. Error across both timescales and time
    ###############################################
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

    ax_epsilon = Axis3(g_error[1, 1],
            xlabel=L"\text{ time, } t \text{ (h)}", ylabel=L"\tau_\rho \text{ (h)}", zlabel=L"\tau_y \text{ (h)}",
            ylabelrotation=(3.7/2)*π,
            zlabelrotation=(1/2)*π,
            xticklabelsize=ticklabelsize, yticklabelsize=ticklabelsize, zticklabelsize=ticklabelsize,
            xticks=([3, 6, 9], [L"3", L"6", L"9"]),
            yticks=([0, 1, 1.9], [L"0", L"1", L"2"]),
            zticks=([0, 1, 2], [L"0", L"1", L"2"]),
            azimuth=-.77*π,
            xlabelsize=labelsize, ylabelsize=labelsize, zlabelsize=labelsize,
            xlabeloffset=40, ylabeloffset=40, zlabeloffset=55,
            limits=(0, 10., 0., 2., 0., 2.))
    #
    pl = volume!(ax_epsilon, (minimum(tspan), maximum(tspan)), (minimum(τ_s), maximum(τ_s)), (minimum(τ_y), maximum(τ_y)),
            z_vals, transparency=true, alpha=0.9, inspectable=true, absorption=.5, colormap=labramp(err_anchors, 64))
    #
    Colorbar(g_error[1, 2], pl, label=L"\text{error, }\epsilon \text{ (h)}",
            height=Relative(.6), labelsize=labelsize, labelrotation=.5*π,
            ticks=([0, .5, 1], [L"0", L"0.5", L"1"]), ticklabelsize=ticklabelsize,
            size=colorbarsize, ticklabelcolor=col_err, labelcolor=col_err)
    #
    rowgap!(g_error, 1, Relative(0.05))

    ###########################################################################
    # Add subplot labels
    Label(g_error[1, 1, TopLeft()], L"\textbf{a}",
        fontsize=subplotlabelsize,
        font=:bold,
        padding=(0, 20, 5, 0),
        halign=:right)
    #
    Label(g_error[2, 1, TopLeft()], L"\textbf{b}",
        fontsize=subplotlabelsize,
        font=:bold,
        padding=(0, 20, 5, 0),
        halign=:right)
    #

    (!isdir(save_path)) && (mkpath(save_path))
    save(joinpath(save_path, string("supp_approx.png")), fig)
end


#####################################

function makeSuppl_lognormality()
    fig = Figure(size=(2280, 1520), figure_padding=50)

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
    hist!(ax, lnw_pool, normalization=:pdf, bins=200, color=col_hist_lognorm, label=L"\text{empirical } \ln \tilde{w}_i")
    lines!(ax, x, pdf.(fw, x), linewidth=linewidth, color=:red, label=L"\text{fitted } \mathcal{N}(\mu_{\ln \tilde{w}},\, \sigma_{\ln \tilde{w}}^2)")
    axislegend(ax, position=:rt, labelsize=legendlabelsize, framevisible=false, patchsize=(linewidth*8, linewidth*8))

    (!isdir(save_path)) && (mkpath(save_path))
    save(joinpath(save_path, string("supp_lognormality.png")), fig)
end


function makeSuppl_std_preservation()
    fig = Figure(size=(2280, 1520), figure_padding=50)

    # Define text size parameters
    labelsize = 42
    ticklabelsize = 28

    # Define style parameters
    markersize = 25
    linewidth = 4

    # --- Load data
    folder_name = "monteCarlo"
    save_folder = datadir("paper", folder_name)
    save_name = "approx_statistics"
    fid = h5open(joinpath(save_folder, save_name), "r")
    mu_w = read(fid["data/mu_norm"])     # Effective log mean of normalised weights
    close(fid)

    N_vals  = collect(500:500:4500)
    sigma_w_vals = collect(.5:0.1:2.0)
    sd_cols = labramp(ramp_tauy, length(sigma_w_vals))   # same ramp as Fig. 2d
    n_samples = 10_000
    rng = MersenneTwister(42)

    results = Dict()

    for sigma_w in sigma_w_vals
        stds_empirical = Float64[]
        for N in N_vals
            lnw_pool = Float64[]
            for _ in 1:n_samples
                w_eff  = exp.(mu_w .+ sigma_w .* randn(rng, N))
                w_norm = w_eff ./ sum(w_eff)
                append!(lnw_pool, log.(w_norm))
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

    for (k, sigma_w) in enumerate(sigma_w_vals)
        hlines!(ax, [sigma_w]; linestyle=:dash, linewidth=linewidth, color=sd_cols[k])
        scatter!(ax, N_vals, results[sigma_w]; markersize=markersize, color=sd_cols[k])
    end

    # --- Colour bar: one discrete bin per input σ_w, centred on its value
    Δσ = step(.5:0.1:2.0)
    Colorbar(fig[1, 2];
             colormap=cgrad(sd_cols; categorical=true),
             limits=(first(sigma_w_vals) - Δσ/2, last(sigma_w_vals) + Δσ/2),
             ticks=([0.5, 1., 1.5, 2.], [L"0.5", L"1", L"1.5", L"2"]),
             label=L"\sigma_w", labelsize=labelsize, ticklabelsize=ticklabelsize,
             width=25)
    colgap!(fig.layout, 20)

    (!isdir(save_path)) && (mkpath(save_path))
    save(joinpath(save_path, string("supp_std_preservation.png")), fig)
end

function makeSuppl_inputDrive()
    fig = Figure(size=(2280, 1520), figure_padding=50)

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
                xlabel=L"I = \sum_i x_i \tilde{w}_i \text{ (Hz)}", xlabelsize=labelsize,
                ylabel=L"\text{density (Hz}^{-1}\text{)}", ylabelsize=labelsize,
                xticks=([32, 34, 36, 38], [L"32", L"34", L"36", L"38"]), xticklabelsize=ticklabelsize,
                yticks=([0.1, 0.3, 0.5, 0.7], [L"0.1", L"0.3", L"0.5", L"0.7"]), yticklabelsize=ticklabelsize,
                limits=(31.7, 37.3, 0., 0.8))
    hist!(ax_approx, dr, normalization=:pdf, bins=1000, color=col_hist_drive, label=L"\text{empirical dist.}")
    lines!(ax_approx, x_vals, pdf.(fw_dist, x_vals); linewidth=linewidth, color=cm50[22], label=L"\text{FW approximation}")
    axislegend(ax_approx, position=:rt, labelsize=legendlabelsize, patchsize=(linewidth*5, linewidth*5), framevisible=false)

    (!isdir(save_path)) && (mkpath(save_path))
    save(joinpath(save_path, string("supp_inputDrive.png")), fig)
end

function makeSuppl_boxPlots()
    fig = Figure(size=(1920, 1280), figure_padding=50)

    g_boxpl = fig[1, 1] = GridLayout()

    # Define text size parameters
    labelsize = 42
    ticklabelsize = 28
    legendlabelsize = 38

    # Define style parameters
    markersize = 18
    linewidth = 4

    # Define colors
    colors_ttx = fills_ttx   # same colours as Fig. 3 (top, mid, bottom)

    ###############################################
    ### S4.a. Load the fitted timescale pairs
    ###############################################
    # Returns (τ_y, τ_ρ) in hours for one grid-search result file
    loadFit(folder_name, save_name) = begin
        save_folder = datadir("cluster", folder_name)
        fid = h5open(joinpath(save_folder, save_name), "r")
        results = read(fid["results/result"])
        tes = read(fid["results/tau_e"])
        tas = read(fid["results/tau_a"])
        close(fid)
        # Collect the indices of the data points of interest
        N_data_points = count(results .> 0)
        indices_te = zeros(Int, N_data_points)
        indices_ta = zeros(Int, N_data_points)
        indx = 1
        for tai in eachindex(tas)
            for tei in eachindex(tes)
                (results[tei, tai] == 0) && (continue)
                indices_te[indx] = tei
                indices_ta[indx] = tai
                indx += 1
            end
        end
        # Find only the meaningful indices (mean across y axis)
        x = zeros(length(unique(indices_ta)))
        y = zeros(length(x))
        indx = 1
        for (ii, tai) in enumerate(unique(indices_ta))
            indxs_a = findall(i->i==tai, indices_ta)
            x[ii] = tas[tai]
            y[ii] = mean(tes[indices_te[indx:(indx+length(indxs_a)-1)]])
            indx = indx + length(indxs_a)
        end
        (x ./ 3_600_000., y ./ 3_600_000.)
    end

    x_local, y_local = loadFit("Ibata", "fitted_params_Ibata_soma_highres")
    x_bath, y_bath = loadFit("Ibata", "fitted_params_Ibata_bath_highres")
    x_tur, y_tur = loadFit("turrigiano", "fitted_params_Turrigiano")

    ###############################################
    ### S4.b. Boxplot of τ_y and τ_ρ per case
    ###############################################
    ax_boxpl = Axis(g_boxpl[1, 1],
            ylabel=L"\text{timescale (h)}", ylabelsize=labelsize,
            xticks=([1, 2, 3], [L"\text{w/ astr. (somatic)}", L"\text{w/ astr. (bath)}", L"\text{w/o astr. (bath)}"]), xticklabelsize=ticklabelsize,
            yticks=([1., 10., 100.], [L"10^0", L"10^1", L"10^2"]),
            yticklabelsize=ticklabelsize, yscale=log10,
            limits=(0.71, 3.29, 0.15, 250.))
    #
    for (k, (ty, tr, c)) in enumerate(zip((x_local, x_bath, x_tur), (y_local, y_bath, y_tur), colors_ttx))
        # τ_y: open box outlined in the condition colour
        boxplot!(ax_boxpl, fill(k - .11, length(ty)), ty, color=:white, strokecolor=c, strokewidth=linewidth*.7,
                whiskercolor=c, mediancolor=c, whiskerlinewidth=linewidth*.7, medianlinewidth=linewidth*.7, width=0.25)
        # τ_ρ: filled box
        boxplot!(ax_boxpl, fill(k + .11, length(tr)), tr, color=c,
                whiskerlinewidth=linewidth*.7, medianlinewidth=linewidth*.7, width=0.25)
    end
    #
    scatter!(ax_boxpl, 0.001, 0.001, marker=:rect, markersize=markersize*2., color=:white, strokecolor=:gray20, strokewidth=2, label=L"\text{activity sensor, }\tau_y")
    scatter!(ax_boxpl, 0.001, 0.001, marker=:rect, markersize=markersize*2., color=colors_ttx[2], label=L"\text{homeostatic regulator, }\tau_\rho")
    axislegend(ax_boxpl, position=(.05, .99), labelsize=legendlabelsize, patchlabelgap=20, padding=(20, 20, 0, 0))

    (!isdir(save_path)) && (mkpath(save_path))
    save(joinpath(save_path, string("supp_boxPlots.png")), fig)
end
