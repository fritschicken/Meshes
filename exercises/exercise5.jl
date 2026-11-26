using Quantica, Optim, CairoMakie, Printf, LinearAlgebra, SparseArrays
# ── parameters (reduced units: energy δω = 2πT_c, length ξ₀ = √(D/δω), T in units of T_c) ──
W, N   = 10, 50           # sheet width in ξ₀, cells per side
a0     = W/N              # grid spacing
R_hole = 0.0              # half-width of a central square hole (0 = solid sheet, e.g. 2.5 for a ring)
region = R_hole > 0 ? RP.square(W) & !RP.square(2R_hole) : RP.square(W)   # Quantica regions combine with &, |, !
ωD     = 20.0             # Debye cutoff in δω
T      = 0.1              # temperature in T_c

matsubara(T, mmax) = vec([(m+1/2) * T for m in 0:mmax])

λN₀(T, mmax) = 1 / (log(T) + sum(1/(m + 1/2) for m in 0:mmax))

# ── geometry with Quantica ──────────────────────────────────────────────────────────
# Sites sit at the cell centres of an N×N grid on [-W/2, W/2]² that lie inside `region`.
# Link factor: Quantica passes dr = r_i − r_j for the matrix element H[i, j], so with this
# model H[i, j] = U_ij = e^{-iφ_ij},  φ_ij = (B/2)(x_mid (y_j − y_i) − y_mid (x_j − x_i)).
function geometry(W, N, region)
    a0    = W/N
    shift = iseven(N) ? a0/2 : 0.0                       # puts sites at the cell centres
    h = LP.square(a0 = a0) |> transform(r -> r .+ shift) |> supercell(; region) |>
        @hopping((r, dr; B = 0) -> cis(B/2 * (r[1]*dr[2] - r[2]*dr[1])); range = a0)
    rs = sites(lattice(h))

    I, J, _ = findnz(h(; B = 0.0)[()])
    keep  = I .< J                                       # each link once
    links = collect(zip(I[keep], J[keep]))

    # closed loop of sites along the outer edge, counter-clockwise (for the vorticity).
    edgeregion = RP.square(W) & !RP.square(W - 2a0)
    edge = [i for i in eachindex(rs) if edgeregion(rs[i])]
    sort!(edge, by = i -> atan(rs[i][2], rs[i][1]))       # region selects, sort orders the loop

    return (; h, rs, links, edge, Ns = length(rs), a0)
end


# one U per link, in the same order as geo.links (rebuild when B changes)
linkfactors(geo, B) = (H = geo.h(; B)[()]; [H[i, j] for (i, j) in geo.links])

# flux through the W×W sheet in units of Φ₀ = h/2e  →  B = 2π (Φ/Φ₀) / W²
B_of_flux(Φ) = 2π * Φ / W^2


gap(γ, p) = p.λ * p.T * vec(sum(2γ ./ (1 .+ abs2.(γ)), dims=2))     # Eq. (22), one Δ per site

function Ω(γ, p)
    (; T, ωs, λ, Us, links, a0) = p
    s = abs2.(γ)

    ΩΔ = - a0^2 * λ * T^2 * 2 * sum(abs2, vec(sum(γ ./ (1 .+ s), dims=2)))
    Ωω = -2*a0^2*T * sum(ωs' ./ (1 .+ s))

    Ωlink = 0.0
    for (l, (i, j)) in enumerate(links), m in axes(γ, 2)
        d = Us[l] * γ[j, m] - γ[i, m]
        w = (1/(1 + s[i, m])^2 + 1/(1 + s[j, m])^2) / 2
        Ωlink += T * w * abs2(d)
    end

    return ΩΔ + Ωω + Ωlink
end

Ω_normal(p) = -2p.a0^2 * p.T * p.Ns * sum(p.ωs)                     # γ = 0

# discrete Eq. (24): ∂Ω/∂γ*[i, m], an Ns × M complex matrix like γ
function δΩ_δγ(γ, p)
    (; T, ωs, λ, Us, links, a0) = p
    s = abs2.(γ)
    # gap per site, Eq. (22)
    Δ = λ * T * vec(sum(2γ ./ (1 .+ s), dims=2))          

    gc = zeros(ComplexF64, size(γ))

    # site term: uniform Eq. (24) times a0²
    for i in axes(γ, 1), m in axes(γ, 2)
        g = γ[i, m]
        gc[i, m] += a0^2 * T * (2ωs[m] * g + conj(Δ[i]) * g^2 - Δ[i]) / (1 + s[i, m])^2
    end

    # link term: each link (i, j) contributes to both of its end sites
    for (l, (i, j)) in enumerate(links), m in axes(γ, 2)
        d = Us[l] * γ[j, m] - γ[i, m]
        w = (1/(1 + s[i, m])^2 + 1/(1 + s[j, m])^2) / 2
        gc[i, m] += T * (-w * d               - γ[i, m] * abs2(d) / (1 + s[i, m])^3)
        gc[j, m] += T * ( w * conj(Us[l]) * d - γ[j, m] * abs2(d) / (1 + s[j, m])^3)
    end

    return gc
end

function loc_current(γ, p)
    (; T, ωs, λ, Us, links, a0) = p
    s = abs2.(γ)
    J = zeros(length(links))
    for (l, (i, j)) in enumerate(links), m in axes(γ, 2)
        dif = conj(γ[i, m]) *Us[l] * γ[j, m]
        w = (1/(1 + s[i, m])^2 + 1/(1 + s[j, m])^2) / 2
        J[l] += w * imag(dif)
    end
    return J .* (T/a0)
end

# current vector at each site: average of the bond currents on the x-links (y-links) touching it.
# J[l] flows from i to j; projecting on +x / +y needs the link direction, which can point either way.
function site_currents(J, geo)
    jx, jy, nx, ny = zeros(geo.Ns), zeros(geo.Ns), zeros(geo.Ns), zeros(geo.Ns)
    for (l, (i, j)) in enumerate(geo.links)
        dr = geo.rs[j] - geo.rs[i]
        if abs(dr[1]) > abs(dr[2])                       # x-link
            jx[i] += sign(dr[1]) * J[l]; jx[j] += sign(dr[1]) * J[l]; nx[i] += 1; nx[j] += 1
        else                                             # y-link
            jy[i] += sign(dr[2]) * J[l]; jy[j] += sign(dr[2]) * J[l]; ny[i] += 1; ny[j] += 1
        end
    end
    return jx ./ max.(nx, 1), jy ./ max.(ny, 1)
end

# net current flowing out of each site: vanishes at a converged minimum (current conservation)
function divergence(J, geo)
    div = zeros(geo.Ns)
    for (l, (i, j)) in enumerate(geo.links)
        div[i] += J[l]; div[j] -= J[l]
    end
    return div
end

# --- real-vector interface for Optim:  x = [vec(Re γ); vec(Im γ)] ---------------
pack(γ) = [vec(real(γ)); vec(imag(γ))]
unpack(x, Ns) = (n = length(x) ÷ 2; reshape(complex.(x[1:n], x[n+1:end]), Ns, :))

# ∂Ω/∂x for real x: 2 Re and 2 Im of ∂Ω/∂γ*
gradient_x(γ, p) = (gc = δΩ_δγ(γ, p); [vec(2 .* real.(gc)); vec(2 .* imag.(gc))])

# --- vorticity L: winding of arg Δ around the outer edge (total vortex number) ------
function winding(Δ, edge)
    θ = angle.(Δ[edge])
    dθ = diff([θ; θ[1]])
    return round(Int, sum(rem2pi.(dθ, RoundNearest)) / 2π)
end

# --- one minimization --------------------------------------------------------------
function minimize(p, γstart; noise = 0.0)
    γ0 = γstart .+ noise .* randn(ComplexF64, size(γstart))
    f(x) = Ω(unpack(x, p.Ns), p)
    g!(G, x) = (G .= gradient_x(unpack(x, p.Ns), p))
    res = optimize(f, g!, pack(γ0), LBFGS(), Optim.Options(g_tol = 1e-7, iterations = 20_000))
    γ = unpack(Optim.minimizer(res), p.Ns)
    return (; γ, Ω = Optim.minimum(res), res)
end

# --- one flux point -----------------------------------------------------------------
function solve_at(Φ, γstart; noise = 0.0)
    p   = (; p0..., Us = linkfactors(geo, B_of_flux(Φ)))
    sol = minimize(p, γstart; noise)
    Δ   = gap(sol.γ, p)
    return (; Φ, γ = sol.γ, Δ, ΔΩ = (sol.Ω - Ω_normal(p)) / W^2, L = winding(Δ, geo.edge),
              conv = Optim.converged(sol.res))
end

report(r) = @printf("Φ/Φ₀ = %5.2f   (Ω−Ω_N)/W² = %+.5f   L = %d   max|Δ| = %.4f   conv = %s\n",
                    r.Φ, r.ΔΩ, r.L, maximum(abs, r.Δ), r.conv)

# --- 1. flux sweep up and down: discovers the vortex states ------------------------
# Continuation from the previous solution; small noise breaks the square symmetry so vortices can enter.
function sweep(fluxes, γstart)
    γ, out = γstart, []
    for Φ in fluxes
        r = solve_at(Φ, γ; noise = 0.02)
        push!(out, r); report(r)
        γ = r.γ
    end
    return out
end

# --- 2. follow every vorticity branch L over its whole range of (meta)stability -----
# A tiny noise keeps the minimizer on the branch while it is a true local minimum, but lets it
# fall off symmetric saddle points (e.g. a centred vortex that is no longer stable).
function follow(seed)
    pts = [seed]
    for dir in (+step(fluxes), -step(fluxes))
        γ, Φ = seed.γ, seed.Φ + dir
        while first(fluxes) - 1e-9 <= Φ <= last(fluxes) + 1e-9
            r = solve_at(Φ, γ; noise = 1e-3)
            r.L == seed.L || break          # branch ended: the state changed vorticity
            push!(pts, r)
            γ, Φ = r.γ, Φ + dir
        end
    end
    return sort(pts, by = r -> r.Φ)
end

# --- figure creation ----------------------------------------------------------------
# supercurrent arrows for a solved state r, on every second site so the arrows stay readable
function draw_currents!(ax, r)
    p    = (; p0..., Us = linkfactors(geo, B_of_flux(r.Φ)))      # link factors of that flux
    jx, jy = site_currents(loc_current(r.γ, p), geo)
    k(x) = round(Int, (x + W/2 - a0/2) / a0)                     # grid index of a coordinate
    sel  = [i for i in eachindex(geo.rs) if iseven(k(geo.rs[i][1])) && iseven(k(geo.rs[i][2]))]
    vecs = [Vec2f(jx[i], jy[i]) for i in sel]
    arrows2d!(ax, Point2f.(geo.rs[sel]), vecs, color = :white,
              lengthscale = 1.6a0 / max(maximum(norm, vecs), eps(Float32)))
end

function mapfigure(values, colorrange, colormap, label, titlefun; currents = false)
    fig = Figure(size = (400ncol + 100, 400cld(length(shown), ncol)))
    for (c, r) in enumerate(shown)
        row, col = fldmod1(c, ncol)
        ax = Axis(fig[row, col], aspect = DataAspect(), title = titlefun(r))
        poly!(ax, cells, color = values(r), colorrange = colorrange, colormap = colormap)
        currents && draw_currents!(ax, r)
        hidedecorations!(ax)
    end
    Colorbar(fig[:, ncol + 1], limits = colorrange, colormap = colormap, label = label)
    return fig
end

function omega_figure(geotag, T, Ls, branches, ground, )
    fig1 = Figure(size = (800, 650))
    ax1 = Axis(fig1[1, 1], ylabel = "(Ω − Ω_N) / W²   [N₀ δω²]",
            title = "Al $geotag, W = $W ξ₀, T = $T T_c")
    for L in Ls
        b = branches[L]
        lines!(ax1, [r.Φ for r in b], [r.ΔΩ for r in b], label = "L = $L", linewidth = 2)
    end
    scatter!(ax1, [r.Φ for r in ground], [r.ΔΩ for r in ground], color = :black, markersize = 6, label = "ground state")
    axislegend(ax1, position = :rb)
    ax2 = Axis(fig1[2, 1], xlabel = "Φ / Φ₀", ylabel = "ground-state L")
    scatterlines!(ax2, [r.Φ for r in ground], [r.L for r in ground], color = :black)
    linkxaxes!(ax1, ax2); rowsize!(fig1.layout, 2, Relative(0.3))
    return fig1
end


# --- fixed parameters: computed once -----------------------------------------------
geo  = geometry(W, N, region)
mmax = floor(Int, ωD / T - 1/2)
ωs   = matsubara(T, mmax)
p0   = (; T, ωs, λ = λN₀(T, mmax), Us = linkfactors(geo, 0.0), geo.links, geo.Ns, geo.a0)
@printf("geometry: %d sites, %d links, %d edge sites\n", geo.Ns, length(geo.links), length(geo.edge))

# --- B = 0: start from the uniform bulk solution plus small noise ------------------
Δ0     = 0.2807
γ_bulk = Δ0 ./ (ωs .+ sqrt.(ωs .^ 2 .+ Δ0^2))     # length M: one value per frequency
γ_uni  = repeat(transpose(γ_bulk), geo.Ns, 1)     # Ns × M: the same row at every site
sol0   = minimize(p0, γ_uni; noise = 0.00)
@printf("B = 0: converged = %s, |Δ| ∈ [%.5f, %.5f]\n",
        Optim.converged(sol0.res), extrema(abs.(gap(sol0.γ, p0)))...)

# --- flux sweep up and down --------------------------------------------------------
fluxes = 0:0.2:8.0
println("\n── sweep up ──")
up = sweep(fluxes, sol0.γ)
println("\n── sweep down ──")
down = reverse(sweep(reverse(fluxes), up[end].γ))

# --- follow every vorticity branch L over its whole range of (meta)stability -------
found    = vcat(up, down)
Ls       = sort(unique(r.L for r in found))
branches = Dict(L => follow(found[findfirst(r -> r.L == L, found)]) for L in Ls)
for L in Ls
    b = branches[L]
    @printf("branch L = %d: (meta)stable for Φ/Φ₀ ∈ [%.2f, %.2f]\n", L, first(b).Φ, last(b).Φ)
end

# ground state at each flux: the lowest Ω over every state computed there (sweeps + followed branches).
# The sweeps cover every flux, so there is always at least one candidate.
allstates = vcat(found, [r for L in Ls for r in branches[L]])
ground = map(fluxes) do Φ
    cands = [r for r in allstates if abs(r.Φ - Φ) < 1e-9]
    cands[argmin([r.ΔΩ for r in cands])]
end
println("\nground-state vorticity:")
for r in ground
    @printf("  Φ/Φ₀ = %5.2f  L = %d\n", r.Φ, r.L)
end

# --- plots -------------------------------------------------------------------------
mkpath("Figures")
geotag = R_hole > 0 ? "ring" : "sheet"

fig1 = omega_figure(geotag, T, Ls, branches, ground)
save("Figures/ex5_$(geotag)_Omega_vs_flux.png", fig1)

# |Δ(r)| and arg Δ(r): one ground state per vorticity, at the middle of its ground-state range.
# Each site is drawn as its a0 × a0 cell, so any geometry (also with a hole) is drawn correctly.
shown = [ground[round(Int, (findfirst(r -> r.L == L, ground) + findlast(r -> r.L == L, ground)) / 2)]
         for L in sort(unique(r.L for r in ground))]
cells = [Rect2f(r[1] - a0/2, r[2] - a0/2, a0, a0) for r in geo.rs]
ncol  = min(length(shown), 3)

# matplotlib's twilight_shifted (not built into Makie): twilight rolled by half, then reversed
twilight_shifted = (c = Makie.to_colormap(:twilight); reverse(circshift(c, -length(c) ÷ 2)))
fig3 = mapfigure(r -> angle.(r.Δ), (-π, π), twilight_shifted, "arg Δ",
                 r -> @sprintf("arg Δ, Φ/Φ₀ = %.2f, L = %d", r.Φ, r.L))
save("Figures/ex5_$(geotag)_Delta_phase.png", fig3)

# |Δ(r)| with the supercurrent j_s(r) on top
fig4 = mapfigure(r -> abs.(r.Δ), (0, Δ0), :viridis, "|Δ| / δω",
                 r -> @sprintf("|Δ| and j_s, Φ/Φ₀ = %.2f, L = %d", r.Φ, r.L); currents = true)
save("Figures/ex5_$(geotag)_currents.png", fig4)

# current conservation check: net current out of every site should vanish at the minimum
println("\ncurrent conservation:")
for r in shown
    J = loc_current(r.γ, (; p0..., Us = linkfactors(geo, B_of_flux(r.Φ))))
    @printf("  Φ/Φ₀ = %5.2f  L = %d   max|div j| / max|j| = %.1e\n",
            r.Φ, r.L, maximum(abs, divergence(J, geo)) / max(maximum(abs, J), eps()))
end
