using Quantica, CairoMakie, StaticArrays, LinearAlgebra, SparseArrays, Optim, Printf, Random

function unit_coords(N, d_nn)
    # Reference vertical nearest-neighbor bond (startB is the hub, startA a rim site).
    startA = SVector(0.0, -d_nn / 2)
    startB = SVector(0.0,  d_nn / 2)

    # Bond directions used to draw the triangular pieces of the unit cell.
    d1 = d_nn .* SVector(sqrt(3) / 2, -0.5)
    d2 = d_nn .* SVector(sqrt(3) / 2,  0.5)
    d3 = startB - startA                     # already has length d_nn

    # Second rim site (the center of the clipping hexagon).
    center = startB + d1

    edge = SVector{2, Float64}[]
    hub = SVector{2, Float64}[startB]
    rim = SVector{2, Float64}[startA, center]
    inside = SVector{2, Float64}[]

    # Step vectors for subdividing each nearest-neighbor segment.
    a1 = d1 / (N - 1)
    a3 = d3 / (N - 1)
    a2 = d2 / (N - 1)

    for i in 1:(N - 2)
        # Outer-edge subdivision points.
        pt_n = startA + i .* a3
        pt_m = startA + i .* a1
        pt_k = startB + i .* a2

        # Inner subdivision points mirrored from the center site.
        pt_p = center - i .* a1
        pt_q = center - i .* a3
        pt_r = center + i .* a2
        push!(edge, pt_n, pt_m, pt_k) 
        push!(inside, pt_p, pt_q, pt_r)
    end
    return hub, rim, edge, inside
end

function hexagon_region(r, center, d_nn; eps = 1e-5)

    dx = r[1] - center[1]
    dy = r[2] - center[2]

    # Distance from the center to an edge, with a small tolerance.
    r_in = d_nn * (sqrt(3) / 2) + eps

    # Projections along the three independent edge normals.
    c1 = abs(dx)
    c2 = abs(0.5 * dx + (sqrt(3) / 2) * dy)
    c3 = abs(-0.5 * dx + (sqrt(3) / 2) * dy)

    return (c1 <= r_in) && (c2 <= r_in) && (c3 <= r_in)
end

function multi_hexagon_region(r, centers, d_nn; eps = 1e-5)
    return any(c -> hexagon_region(r, c, d_nn; eps = eps), centers)
end

peierls(B, r, dr) = cis(B * (r[1] * dr[2]))

function geometry(d_nn, M, N)
    a = sqrt(3) * d_nn
    A1 = SVector(a * cos(π/3), a * sin(π/3))
    A2 = SVector(a * cos(π/3), -a * sin(π/3))
    S_rhombus = (sqrt(3) / 2) * d_nn^2
    B_of_flux(Φ) = 2π * Φ / S_rhombus
    hub, rim, edg, ins = unit_coords(N, d_nn)
    lat = lattice(sublat(hub, name = :H), sublat(rim, name = :R), sublat(edg, name = :E), sublat(ins, name = :Ins),
                bravais = (A1, A2))

    center_0 = (A1+A2)/2
    hex_centers = [center_0 + i * A1 + j * A2 for i in 0:(M-1), j in 0:(M-1)][:]

    slat = lat |> supercell(region = r -> multi_hexagon_region(r, hex_centers, d_nn))

    l = (d_nn/(N-1)-0.00002,d_nn/(N-1)+0.00002)

    hop = @hopping((r, dr; t = -1.0, B = 0.0) -> -t * peierls(B, r, dr), range = l,
                sublats = ((:E .=> (:E, :H, :R))..., (:Ins .=> (:Ins, :H, :R))...,
                            (:H .=> (:E, :Ins, :R))..., (:R .=> (:E, :Ins, :H))...))
    model = @onsite((; e = 0.0) -> e) + hop
    h = slat |> model

    rs = sites(lattice(h))

    I, J, _ = findnz(h(; B = 0.0)[()])
    keep  = I .< J                                       # each link once
    links = collect(zip(I[keep], J[keep]))

    # point weights w_i = z_i hw / 2: the wire length belonging to site i (half of each touching link)
    hw = d_nn / (N - 1)                                  # wire spacing (h is the Hamiltonian)
    z  = zeros(Int, length(rs))
    for (i, j) in links
        z[i] += 1
        z[j] += 1
    end
    w = z .* hw ./ 2                                     # sum(w) = total wire length = length(links) * hw

    return (; h, rs, links, Ns = length(rs), d_nn, hw, z, w, B_of_flux)
end

linkfactors(geo, B) = (H = geo.h(; B)[()]; [H[i, j] for (i, j) in geo.links])

matsubara(T, mmax) = vec([(m+1/2) * T for m in 0:mmax])

λN₀(T, mmax) = 1 / (log(T) + sum(1/(m + 1/2) for m in 0:mmax))

gap(γ, p) = p.λ * p.T * vec(sum(2γ ./ (1 .+ abs2.(γ)), dims=2))     # Eq. (22), one Δ per site

# 1D wires: site terms carry the point weight w_i (length, instead of exercise5's area a0²);
# the link term is hw · |d/hw|² = |d|²/hw.
# Finite wire width W: across the wire ⟨A_∥²⟩ = B² W²/12 (y measured from the centre line, so it
# adds to the Peierls phase with no cross term). With B already in units of 2e/ħ, q_B² = (B W)²/12,
# entering like the Corbino kin term: T q_B² u/(1+u)² per length. This pair breaking is what kills
# superconductivity at high flux (without it everything is periodic in Φ).
function Ω(γ, p)
    (; T, ωs, λ, Us, links, w, hw, qB2) = p
    s = abs2.(γ)

    ΩΔ = - λ * T^2 * 2 * sum(w .* abs2.(vec(sum(γ ./ (1 .+ s), dims=2))))
    Ωω = -2T * sum(w .* (ωs' ./ (1 .+ s)))
    ΩB = T * qB2 * sum(w .* (s ./ (1 .+ s) .^ 2))

    Ωlink = 0.0
    for (l, (i, j)) in enumerate(links), m in axes(γ, 2)
        d = Us[l] * γ[j, m] - γ[i, m]
        wl = (1/(1 + s[i, m])^2 + 1/(1 + s[j, m])^2) / 2
        Ωlink += T * wl * abs2(d) / hw
    end

    return ΩΔ + Ωω + ΩB + Ωlink
end

Ω_normal(p) = -2 * p.T * sum(p.w) * sum(p.ωs)                        # γ = 0

# discrete Eq. (24): ∂Ω/∂γ*[i, m], an Ns × M complex matrix like γ
function δΩ_δγ(γ, p)
    (; T, ωs, Us, links, w, hw, qB2) = p
    s = abs2.(γ)
    Δ = gap(γ, p)

    gc = zeros(ComplexF64, size(γ))

    # site term: uniform Eq. (24) plus the width pair breaking, times the point weight w_i
    # (∂/∂γ* of u/(1+u)² is γ(1−u)/(1+u)³, as in the Corbino residual)
    for i in axes(γ, 1), m in axes(γ, 2)
        g = γ[i, m]
        gc[i, m] += w[i] * T * ((2ωs[m] * g + conj(Δ[i]) * g^2 - Δ[i]) / (1 + s[i, m])^2 +
                                qB2 * g * (1 - s[i, m]) / (1 + s[i, m])^3)
    end

    # link term: each link (i, j) contributes to both of its end sites
    for (l, (i, j)) in enumerate(links), m in axes(γ, 2)
        d = Us[l] * γ[j, m] - γ[i, m]
        wl = (1/(1 + s[i, m])^2 + 1/(1 + s[j, m])^2) / 2
        gc[i, m] += T / hw * (-wl * d               - γ[i, m] * abs2(d) / (1 + s[i, m])^3)
        gc[j, m] += T / hw * ( wl * conj(Us[l]) * d - γ[j, m] * abs2(d) / (1 + s[j, m])^3)
    end

    return gc
end

pack(g) = [vec(real(g)); vec(imag(g))]
unpack(x, Ns) = (k = length(x) ÷ 2; reshape(complex.(x[1:k], x[k+1:end]), Ns, :))

# ∂Ω/∂x for real x: 2 Re and 2 Im of ∂Ω/∂γ*
gradient_x(γ, p) = (gc = δΩ_δγ(γ, p); [vec(2 .* real.(gc)); vec(2 .* imag.(gc))])

function minimize(p, γstart)
    obj(x)      = Ω(unpack(x, p.Ns), p)
    grad!(G, x) = (G .= gradient_x(unpack(x, p.Ns), p))
    res = optimize(obj, grad!, pack(γstart), LBFGS(), Optim.Options(g_tol = 1e-9, iterations = 20_000))
    return (; γ = unpack(Optim.minimizer(res), p.Ns), Ω = Optim.minimum(res), res)
end

# --- supercurrent on every link (from i to j) and its conservation check ----------
function loc_current(γ, p)
    (; T, Us, links, hw) = p
    s = abs2.(γ)
    J = zeros(length(links))
    for (l, (i, j)) in enumerate(links), m in axes(γ, 2)
        wl = (1/(1 + s[i, m])^2 + 1/(1 + s[j, m])^2) / 2
        J[l] += wl * imag(conj(γ[i, m]) * Us[l] * γ[j, m])
    end
    return J .* (T/hw)
end

# net current out of each site: vanishes at a converged minimum (also at the wire sites)
function divergence(J, geo)
    div = zeros(geo.Ns)
    for (l, (i, j)) in enumerate(geo.links)
        div[i] += J[l]; div[j] -= J[l]
    end
    return div
end

# --- plaquettes: the rhombi of the dice network, as counter-clockwise site loops ---
# Faces of the planar graph: arriving at v from u, leave along the next neighbour of v clockwise
# from u. Every directed link is used once; inner faces come out with positive area, the outer
# boundary with negative area.
function plaquettes(geo)
    #all neighbours of each node
    nb = [Int[] for _ in 1:geo.Ns]
    for (i,j) in geo.links #links is triangular
        push!(nb[i], j)
        push!(nb[j], i)
    end
    # angle of neighbour u as seen from the centre site v
    ang(v, u) = ((x, y) = geo.rs[u] - geo.rs[v]; atan(y, x))
    #sort by angle
    for v in eachindex(nb)
        sort!(nb[v], by = u -> ang(v, u))
    end
    #mark seen, anc collect loops
    seen, loops = Set{Tuple{Int, Int}}(), Vector{Int}[]
    for (i, j) in geo.links
        for (v0, u0) in ((i, j), (j, i))
            (v0, u0) in seen && continue
        
            loop, v, u = Int[], v0, u0
            while !((v, u)in seen)
                push!(seen, (v, u))
                push!(loop, v)
                ind = findfirst(==(v), nb[u])
                v, u = u, nb[u][ind > 1 ? ind-1 : end]
            end
            push!(loops,loop)
        end
    end
    #shoelace formula
    area(L) = sum(geo.rs[L[k]][1] * geo.rs[L[mod1(k + 1, end)]][2] -
                  geo.rs[L[mod1(k + 1, end)]][1] * geo.rs[L[k]][2] for k in eachindex(L)) / 2
    return [L for L in loops if area(L) > 0]
end

# Gauge-invariant vortex number of a ccw plaquette with flux f (in Φ₀ = h/2e):
# Σ_loop arg(Δ̄_i U_ij Δ_j) = 2π (n − f). Because U already contains the −2πf, n is an integer.
# H is the Hamiltonian matrix at this flux: H[i, j] = U_ij in either direction (H is Hermitian).
function vorticity(Δ, H, loop, f)
    num = 0.0
    for k in eachindex(loop)
        i, j = loop[k], loop[mod1(k + 1, end)]
        num += angle(conj(Δ[i]) * H[i, j] * Δ[j])
    end
    return round(Int, num / 2π + f)
end

# --- one flux point: Φ is the flux per rhombus in units of Φ₀ = h/2e ----------------
function solve_at(Φ, γstart; noise = 0.0)
    B   = geo.B_of_flux(Φ)
    H   = geo.h(; B)[()]                              # Hamiltonian matrix at this flux
    Us  = [H[i, j] for (i, j) in geo.links]           # link factors, as in linkfactors
    p   = (; p0..., Us, qB2 = (B * W_wire)^2 / 12)    # width pair breaking at this field
    γ0  = γstart .+ noise .* randn(ComplexF64, size(γstart))
    sol = minimize(p, γ0)
    Δ   = gap(sol.γ, p)
    n   = [vorticity(Δ, H, L, Φ) for L in plaqs]
    return (; Φ, γ = sol.γ, Δ, n, L = sum(n), ΔΩ = (sol.Ω - Ω_normal(p)) / sum(geo.w),
              normal = maximum(abs, Δ) < 1e-3Δ0, conv = Optim.converged(sol.res))
end

report(r) = @printf("Φ/Φ₀ = %5.2f   (Ω−Ω_N)/ℓ = %+.5f   L = %2d   |Δ| ∈ [%.4f, %.4f]   conv = %s%s\n",
                    r.Φ, r.ΔΩ, r.L, extrema(abs.(r.Δ))..., r.conv, r.normal ? "   (normal)" : "")

# continuation from the previous solution; a little noise lets vortices enter or leave
function sweep(fluxes, γstart)
    γ, out = γstart, []
    for Φ in fluxes
        r = solve_at(Φ, γ; noise = 0.02)
        push!(out, r); report(r)
        γ = r.γ
    end
    return out
end

# --- parameters (reduced units: energy δω = 2πT_c, length ξ₀ = √(D/δω), T in units of T_c) ──
d_nn = 2.0                # wire length between dice vertices, in ξ₀ (d_nn ≲ 1 kills Δ near f = 1/2)
M    = 3                 # flake: M × M hexagons (3 rhombi each)
N    = 5                 # sites per wire, wire spacing hw = d_nn/(N − 1) (keep hw ≲ 0.2–0.25 ξ₀)
W_wire = 0.2              # wire width in ξ₀ (needs W ≪ ξ₀; 0 = ideal 1D wires, periodic in Φ)
T    = 0.1                # temperature in T_c
ωD   = 10.0                # Debye cutoff in δω
Δ0   = 0.2807             # bulk gap at this T, in δω
fluxes  = 0:0.2:4.0      # flux per rhombus; everything is periodic in Φ with period Φ₀
shown_Φ = [0.2, 0.6, 1.2, 1.7]

# --- fixed parameters: computed once -----------------------------------------------
Random.seed!(1)
geo   = geometry(d_nn, M, N)
plaqs = plaquettes(geo)
mmax  = floor(Int, ωD / T - 1/2)
ωs    = matsubara(T, mmax)
p0    = (; T, ωs, λ = λN₀(T, mmax), Us = linkfactors(geo, 0.0), geo.links, geo.Ns, geo.w, geo.hw, qB2 = 0.0)
@printf("geometry: %d sites, %d links, %d rhombi, wire length %.1f ξ₀, hw = %.3f ξ₀\n",
        geo.Ns, length(geo.links), length(plaqs), sum(geo.w), geo.hw)

# --- B = 0: start from the uniform bulk solution -----------------------------------
γ_bulk = Δ0 ./ (ωs .+ sqrt.(ωs .^ 2 .+ Δ0^2))      # one value per frequency
γ_uni  = repeat(transpose(γ_bulk), geo.Ns, 1)      # the same row at every site
sol0   = minimize(p0, γ_uni)
@printf("B = 0: converged = %s, |Δ| ∈ [%.5f, %.5f]\n",
        Optim.converged(sol0.res), extrema(abs.(gap(sol0.γ, p0)))...)

# --- flux sweep up and down; the ground state is the lower Ω of the two at each flux --
println("\n── sweep up ──")
up = sweep(fluxes, sol0.γ)
println("\n── sweep down ──")
down = reverse(sweep(reverse(fluxes), up[end].γ))
ground = [u.ΔΩ <= d.ΔΩ ? u : d for (u, d) in zip(up, down)]

println("\nground state (n per rhombus):")
for r in ground
    @printf("  Φ/Φ₀ = %4.2f  L = %2d  n = %s\n", r.Φ, r.L, join(r.n))
end

# current conservation: net current out of every site should vanish at the minimum
println("\ncurrent conservation:")
for r in ground
    J = loc_current(r.γ, (; p0..., Us = linkfactors(geo, geo.B_of_flux(r.Φ))))
    @printf("  Φ/Φ₀ = %4.2f   max|div j| = %.1e   max|j| = %.1e\n",     # at Φ = 0, 1 no current flows
            r.Φ, maximum(abs, divergence(J, geo)), maximum(abs, J))
end

# --- plots -------------------------------------------------------------------------
mkpath("Figures")

fig1 = Figure(size = (800, 850))
ax1 = Axis(fig1[1, 1], ylabel = "(Ω − Ω_N) / ℓ   [N₀ δω² ξ₀]",
           title = "Al dice network, d = $d_nn ξ₀, M = $M, T = $T T_c")
lines!(ax1, collect(fluxes), [r.ΔΩ for r in up], label = "sweep up", linewidth = 2)
lines!(ax1, collect(fluxes), [r.ΔΩ for r in down], label = "sweep down", linewidth = 2, linestyle = :dash)
scatter!(ax1, collect(fluxes), [r.ΔΩ for r in ground], color = :black, markersize = 6, label = "ground state")
axislegend(ax1, position = :cb)
ax2 = Axis(fig1[2, 1], ylabel = "|Δ| / δω  (ground state)")
band!(ax2, collect(fluxes), [minimum(abs, r.Δ) for r in ground], [maximum(abs, r.Δ) for r in ground],
      color = (:steelblue, 0.4))
lines!(ax2, collect(fluxes), [sum(abs, r.Δ .* geo.w) / sum(geo.w) for r in ground], color = :steelblue,
       label = "mean")
axislegend(ax2, position = :cb)
ax3 = Axis(fig1[3, 1], xlabel = "Φ / Φ₀  per rhombus", ylabel = "vortices L")
scatterlines!(ax3, collect(fluxes), [r.L for r in ground], color = :black)
lines!(ax3, collect(fluxes), length(plaqs) .* collect(fluxes), color = :gray, linestyle = :dash)
linkxaxes!(ax1, ax2, ax3)
save("Figures/ex6_dice_Omega_vs_flux.png", fig1)

# real-space maps of chosen ground states: |Δ| along the wires with the supercurrent, and arg Δ;
# every rhombus is labelled with its vortex number n (see vortex_labels!)
segs    = [(Point2f(geo.rs[i]), Point2f(geo.rs[j])) for (i, j) in geo.links]
centres = [Point2f(sum(geo.rs[L]) / length(L)) for L in plaqs]
nbs = [Int[] for _ in 1:geo.Ns]
for (i, j) in geo.links
    push!(nbs[i], j); push!(nbs[j], i)
end
# dice vertices: every site except the wire sites, whose two neighbours are collinear with them
# (a hub on the flake boundary can also have z = 2, but its two wires meet at an angle)
iswire(i) = length(nbs[i]) == 2 &&
            abs(det(hcat(geo.rs[nbs[i][1]] - geo.rs[i], geo.rs[nbs[i][2]] - geo.rs[i]))) < 1e-9
vertices = [Point2f(geo.rs[i]) for i in 1:geo.Ns if !iswire(i)]
mids     = [Point2f((geo.rs[i] + geo.rs[j]) / 2) for (i, j) in geo.links]
# one arrow per wire: the links at the middle of each dice bond
atmid    = [minimum(norm(m - v) for v in vertices) > d_nn/2 - geo.hw/2 - 1e-6 for m in mids]

# vortex number n of every rhombus, written at its centre; coloured by the deviation from the
# flux, n − round(Φ): red = extra vortex, blue = missing one, grey = as expected
function vortex_labels!(ax, r)
    r.normal && return                                   # no vortices without Δ
    excess = r.n .- round(Int, r.Φ)
    cols   = [e > 0 ? :red : e < 0 ? :blue : :gray40 for e in excess]
    text!(ax, centres, text = string.(r.n), color = cols,
          align = (:center, :center), fontsize = 14, font = :bold)
end

twilight_shifted = (c = Makie.to_colormap(:twilight); reverse(circshift(c, -length(c) ÷ 2)))
shown = [ground[argmin(abs.(collect(fluxes) .- Φ))] for Φ in shown_Φ]
fig2  = Figure(size = (320length(shown) + 120, 820))
for (c, r) in enumerate(shown)
    p  = (; p0..., Us = linkfactors(geo, geo.B_of_flux(r.Φ)))
    J  = loc_current(r.γ, p)
    ax = Axis(fig2[1, c], aspect = DataAspect(), title = @sprintf("|Δ| and j_s, Φ/Φ₀ = %.2f, L = %d", r.Φ, r.L))
    linesegments!(ax, segs, color = [abs(r.Δ[k]) for (i, j) in geo.links for k in (i, j)],
                  colorrange = (0, Δ0), colormap = :viridis, linewidth = 5)
    dirs = [J[l] * Vec2f(normalize(geo.rs[j] - geo.rs[i])) for (l, (i, j)) in enumerate(geo.links)]
    jmax = max(maximum(abs, J), eps())
    arrows2d!(ax, mids[atmid] .- dirs[atmid] .* (0.45d_nn / jmax) ./ 2, dirs[atmid],
              lengthscale = 0.45d_nn / jmax, color = :black)
    vortex_labels!(ax, r)
    hidedecorations!(ax)

    ax = Axis(fig2[2, c], aspect = DataAspect(), title = @sprintf("arg Δ, Φ/Φ₀ = %.2f", r.Φ))
    linesegments!(ax, segs, color = [angle(r.Δ[k]) for (i, j) in geo.links for k in (i, j)],
                  colorrange = (-π, π), colormap = twilight_shifted, linewidth = 5)
    vortex_labels!(ax, r)
    hidedecorations!(ax)
end
Colorbar(fig2[1, length(shown) + 1], limits = (0, Δ0), colormap = :viridis, label = "|Δ| / δω")
Colorbar(fig2[2, length(shown) + 1], limits = (-π, π), colormap = twilight_shifted, label = "arg Δ")
save("Figures/ex6_dice_maps.png", fig2)