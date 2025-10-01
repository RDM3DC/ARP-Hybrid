#!/usr/bin/env python3
import argparse, os, csv, math, numpy as np, torch, triton, triton.language as tl
import matplotlib.pyplot as plt

# ----------------- Triton ARP kernel -----------------
@triton.jit
def arp_step_kernel(S, G, H, W, alpha, mu, dt, D, iters,
                    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    r0 = tl.program_id(0) * BLOCK_H + tl.arange(0, BLOCK_H)
    c0 = tl.program_id(1) * BLOCK_W + tl.arange(0, BLOCK_W)
    R = r0[:, None]; C = c0[None, :]
    r = tl.minimum(tl.maximum(R, 0), H-1)
    c = tl.minimum(tl.maximum(C, 0), W-1)
    idx = r * W + c
    mask = (R < H) & (C < W)
    g = tl.load(G + idx, mask=mask, other=0.0)
    for _ in range(iters):
        rU=tl.maximum(r-1,0); rD=tl.minimum(r+1,H-1)
        cL=tl.maximum(c-1,0); cR=tl.minimum(c+1,W-1)
        gL=tl.load(G+(r * W + cL), mask=mask, other=0.0)
        gR=tl.load(G+(r * W + cR), mask=mask, other=0.0)
        gU=tl.load(G+(rU* W + c ), mask=mask, other=0.0)
        gD=tl.load(G+(rD* W + c ), mask=mask, other=0.0)
        lap = gL + gR + gU + gD - 4.0 * g
        s = tl.load(S + idx, mask=mask, other=0.0)
        g = tl.maximum(g + dt * (alpha * s - mu * g + D * lap), 0.0)
        tl.store(G + idx, g, mask=mask)

# ----------------- helpers -----------------
def zscore(x): return (x - x.mean()) / (x.std() + 1e-6)
def ema(prev, new, alpha=0.25): return float(new) if prev is None else (1-alpha)*prev + alpha*float(new)

def gaussian_kernel_1d(sigma_px: float, radius_mult=4.0, device="cuda"):
    radius = max(1, int(radius_mult*sigma_px))
    x = torch.arange(-radius, radius+1, device=device, dtype=torch.float32)
    k = torch.exp(-(x**2) / (2.0*sigma_px**2)); return k/k.sum()

def gaussian_blur_2d(x, sigma_px: float):
    if sigma_px <= 0: return x
    k = gaussian_kernel_1d(sigma_px, device=x.device)
    x4 = x[None, None, ...]
    kv = k.view(1,1,-1,1); kh = k.view(1,1,1,-1)
    x_blur = torch.nn.functional.conv2d(x4, kv, padding=(kv.shape[2]//2,0))
    x_blur = torch.nn.functional.conv2d(x_blur, kh, padding=(0,kh.shape[3]//2))
    return x_blur[0,0]

def regression_slope(x, y):
    xr = x.reshape(-1); yr = y.reshape(-1)
    xm = xr.mean(); ym = yr.mean()
    num = (xr*yr).mean() - xm*ym
    den = (xr*xr).mean() - xm*xm + 1e-12
    return (num / den).item()

def tc_allen_dynes(lam, wlog, mu_star=0.10):
    num = 1.04*(1.0 + lam); den = lam - mu_star*(1.0 + 0.62*lam)
    return (wlog/1.2) * torch.exp(-num/den)

def ensure_dir(p): os.makedirs(p, exist_ok=True); return p

# ----------------- RSJ / JJ utilities -----------------
def link_Ic_from_G(G, scale=1.0, eps=1e-8):
    Gx_l = G[:, :-1]; Gx_r = G[:, 1:]
    Gy_u = G[:-1, :]; Gy_d = G[1:, :]
    Ix = 2.0 / (1.0/(Gx_l+eps) + 1.0/(Gx_r+eps))
    Iy = 2.0 / (1.0/(Gy_u+eps) + 1.0/(Gy_d+eps))
    return scale*Ix, scale*Iy

def rsj_grad(phi, Ic_x, Ic_y, Iext, pbc_y=False):
    H, W = phi.shape
    grad = torch.zeros_like(phi)
    dpx = phi[:, :-1] - phi[:, 1:]; Jx = Ic_x * torch.sin(dpx)
    grad[:, :-1] += Jx; grad[:, 1:] -= Jx
    dpy = phi[:-1, :] - phi[1:, :]; Jy = Ic_y * torch.sin(dpy)
    grad[:-1, :] += Jy; grad[1:, :] -= Jy
    if pbc_y:
        Iy_wrap = Ic_y.mean(dim=0, keepdim=True)
        dpyb = phi[-1, :] - phi[0, :]
        Jyb = Iy_wrap * torch.sin(dpyb)
        grad[-1, :] += Jyb[0]; grad[0, :] -= Jyb[0]
    grad -= Iext
    return grad, Jx, Jy

def rsj_relax(phi, Ic_x, Ic_y, Iext, steps=1200, eta=0.15, tol=6e-4, pbc_y=False):
    for t in range(steps):
        grad, _, _ = rsj_grad(phi, Ic_x, Ic_y, Iext, pbc_y=pbc_y)
        phi = phi - eta * grad
        phi = phi - phi.mean()
        if grad.abs().mean() < tol: 
            return phi, True, t+1
    return phi, False, steps

def node_activity_from_J(Jx, Jy, H, W):
    S = torch.zeros((H,W), device=Jx.device)
    S[:, :-1] += Jx.abs(); S[:, 1:] += Jx.abs()
    S[:-1, :] += Jy.abs(); S[1:, :] += Jy.abs()
    return S / 4.0

def twist_stiffness(G, theta=0.05, iters=900, lr=0.15, tol=1e-4):
    H, W = G.shape
    Ic_x, Ic_y = link_Ic_from_G(G, scale=1.0)
    phi = torch.zeros((H,W), device=G.device)
    phi[:, 0]  = 0.0; phi[:, -1] = theta
    mask = torch.ones_like(phi, dtype=torch.bool); mask[:,0]=False; mask[:,-1]=False
    for _ in range(iters):
        Iext = torch.zeros_like(phi)
        grad, _, _ = rsj_grad(phi, Ic_x, Ic_y, Iext, pbc_y=False)
        grad = torch.where(mask, grad, torch.zeros_like(grad))
        phi = phi - lr * grad
        if grad.abs().mean() < tol: break
    dpx = phi[:, :-1] - phi[:, 1:]; Jx = Ic_x * torch.sin(dpx)
    return float(Jx[:, 0].mean() / max(theta, 1e-6))

def grad_energy(G):
    dx = (G[:, 1:] - G[:, :-1]).abs().mean()
    dy = (G[1:, :] - G[:-1, :]).abs().mean()
    return float(dx + dy)

# ----------------- dynamic RSJ coarse factor policy -----------------
CF_CANDIDATES = [16, 8, 4, 2]
JJ_STEPS_BASE = {16: 900, 8: 1100, 4: 1400, 2: 1700}
JJ_INTERVAL_BASE = {16: 4, 8: 3, 4: 2, 2: 1}
JJ_EMA_ALPHA = {16: 0.30, 8: 0.40, 4: 0.55, 2: 0.70}

def choose_dynamic_cf(epoch, E, H, W, slope_c, Ys, frac_300, g_energy):
    cfs = [c for c in CF_CANDIDATES if (H%c==0) and (W%c==0)]
    cf = cfs[0]
    early   = (epoch < 0.30*E)
    mid     = (0.30*E <= epoch < 0.70*E)
    cond_8  = (slope_c > 1.40) or (Ys > 0.20) or (frac_300 > 0.12) or (g_energy > 0.020)
    cond_4  = (slope_c > 1.65) or (Ys > 0.35) or (frac_300 > 0.16) or (g_energy > 0.028)
    cond_2  = (slope_c > 1.85) or (Ys > 0.50) or (frac_300 > 0.22) or (g_energy > 0.036)
    if early:
        cf = cfs[0];      cf = 8 if (cond_8 and 8 in cfs) else cf
    elif mid:
        cf = 8 if (8 in cfs) else cfs[0]; cf = 4 if (cond_4 and 4 in cfs) else cf
    else:
        cf = 4 if (4 in cfs) else (8 if (8 in cfs) else cfs[0]); cf = 2 if (cond_2 and 2 in cfs) else cf
    return cf, JJ_STEPS_BASE[cf], JJ_INTERVAL_BASE[cf], JJ_EMA_ALPHA[cf]

# ----------------- synthetic surrogate fields -----------------
def make_lumps(H, W, centers, sigmas, weights, device='cuda'):
    yy, xx = torch.meshgrid(torch.arange(H, device=device),
                            torch.arange(W, device=device), indexing='ij')
    out = torch.zeros((H,W), device=device, dtype=torch.float32)
    for (r,c), s, w in zip(centers, sigmas, weights):
        out += w * torch.exp(-((yy-r)**2 + (xx-c)**2) / (2.0*s*s))
    return out

# ----------------- Main runner -----------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--size', type=int, default=512)
    p.add_argument('--epochs', type=int, default=300)
    p.add_argument('--viewer', type=int, default=1)
    p.add_argument('--csv', type=str, default='')
    p.add_argument('--frames', type=str, default='')
    p.add_argument('--frame-interval', type=int, default=20)
    p.add_argument('--target-low', type=float, default=0.12)
    p.add_argument('--target-high', type=float, default=0.20)
    p.add_argument('--beta-max', type=float, default=0.45)
    p.add_argument('--beta-cap', type=float, default=0.55)
    p.add_argument('--kappa-start', type=float, default=60.0)
    p.add_argument('--kappa-end', type=float, default=25.0)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--k-arp-early', type=int, default=10)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = 'cuda'
    H=W=args.size; E=args.epochs
    dt=0.5; mu=0.02; K=args.k_arp_early

    # Schedules
    alpha_w, D_w = 0.12, 0.12
    alpha_s, D_s = 0.06, 0.08
    alpha_f, D_f = 0.045, 0.03  # sticky-freeze
    noise_sigma0=1.20; noise_sigma_px=10.0; noise_tau=0.35*E; noise_cut=int(0.50*E)
    burst_every=25; burst_gain=2.0
    beta_warm=int(0.25*E); beta_full=int(0.70*E)
    q_start, q_end = 0.90, 0.75

    def q_schedule(e):
        t = max(0.0, min(1.0, (e - beta_warm) / max(1, (beta_full - beta_warm))))
        return q_start*(1-t) + q_end*t

    # Adaptive κ params
    T_target=300.0
    kappa_start=args.kappa_start; kappa_end=args.kappa_end
    kappa_min, kappa_max = 15.0, 90.0; gamma_iqr=0.6; kappa_unc_w=0.6; kappa_sigma_px=4.0

    # PI control on %Tc>300K and gate quantile q
    p_low, p_high = args.target_low, args.target_high; p_set=0.5*(p_low+p_high)
    Kp_b, Ki_b = 0.50, 0.10; Kp_k, Ki_k = 45.0, 12.0
    beta_cap=args.beta_cap; int_cap=0.30; i_b=0.0; i_k=0.0; p_hat=None
    # slow PI for q
    q_low, q_high = 0.70, 0.92; Kp_q, Ki_q = 0.25, 0.06; i_q=0.0; dq=0.0

    # Risk-gated β maps
    beta_unc_gain_T=1.2; beta_unc_span_T=0.40; beta_sigma_px_T=6.0
    betaJ_max=0.25; betaJ_warm=int(0.20*E); betaJ_full=int(0.60*E)
    beta_unc_gain_J=0.8; beta_unc_span_J=0.35; beta_sigma_px_J=6.0

    # JJ/RSJ configs
    TRAIN_BIAS = 0.12; BIAS_MIN,BIAS_MAX = 0.04,0.60; BIAS_UP,BIAS_DOWN=1.08,0.85
    PHI_WARN, PHI_CRIT = 1.10, 1.45
    IC_SCALE=1.0; PBC_Y=True
    ROI_Q=0.85; ROI_BLUR=1.0

    # Fields (synthetic surrogates)
    lam = 2.0 + 0.9 * make_lumps(H,W, [(120,140),(360,380),(180,320),(380,120)],
                                 [40,60,50,45], [1.0,0.8,0.9,0.7], device=device)
    lam += 0.15*torch.randn((H,W), device=device); lam = lam.clamp(1.2, 3.2)
    wlog = 1700.0 + 600.0 * make_lumps(H,W, [(100,380),(380,260),(240,240)],
                                       [55,70,65], [1.0,0.9,0.8], device=device)
    wlog += 120.0*torch.randn((H,W), device=device); wlog = wlog.clamp(1200.0, 2600.0)
    p_soft = torch.sigmoid(-0.01*(wlog-1700.0) + 0.5*torch.randn((H,W), device=device))
    S_base = 1.0*lam + 0.35*torch.log(wlog.clamp_min(1.0)) - 0.7*p_soft

    G = torch.zeros((H,W), device=device)
    grid = ( (H+15)//16, (W+15)//16 )
    # viewer
    viewer = bool(args.viewer) and (H<=512)
    if viewer:
        plt.ion(); fig, axs = plt.subplots(1,2, figsize=(10,5))
        imG  = axs[0].imshow(np.zeros((H,W)), cmap='turbo', vmin=0, vmax=1); axs[0].set_title("G")
        imTc = axs[1].imshow(np.zeros((H,W)), cmap='inferno', vmin=250, vmax=520); axs[1].set_title("Tĉ (K) + 300K")
        plt.tight_layout(); plt.show(block=False)

    # outputs
    if args.csv:
        ensure_dir(os.path.dirname(args.csv))
        csvf = open(args.csv, 'w', newline=''); writer = csv.writer(csvf)
        writer.writerow(["epoch","slope_base","slope_curr","G_mean","Tc95","pct_Tc_gt_300","pct_Tc_gt_300_EMA",
                         "beta_T","betaJ_sched","q_base","q_PI","TRAIN_BIAS","CF","RSJ_steps","JJ_interval","grad_energy","Ys"])
    else:
        writer=None
    if args.frames: ensure_dir(args.frames)
    # state
    Tc_iqr0=None; SJJ_prev=torch.zeros((H,W), device=device)
    # main loop
    for epoch in range(E):
        # Tc and stats
        Tc_hat = tc_allen_dynes(lam, wlog)
        q10 = torch.quantile(Tc_hat,0.10); q90 = torch.quantile(Tc_hat,0.90)
        Tc_iqr = (q90 - q10); Tc_iqr0 = Tc_iqr.detach() if Tc_iqr0 is None else Tc_iqr0
        # Adaptive κ baseline
        t_ep = max(0.0, min(1.0, (epoch - beta_warm) / max(1, (beta_full - beta_warm))))
        kappa_base = args.kappa_start*(1.0-t_ep) + args.kappa_end*t_ep
        scale_iqr = torch.clamp((Tc_iqr/(Tc_iqr0+1e-6))**0.6, 0.6, 1.6)
        kappa_global = float(torch.clamp(kappa_base*scale_iqr, kappa_min, kappa_max))
        # noise
        sigma=0.0
        if epoch<=noise_cut:
            sigma = noise_sigma0*math.exp(-epoch/noise_tau)
            if burst_every>0 and epoch%burst_every==0 and epoch>0: sigma *= burst_gain
        # baseline beta schedule
        if epoch<beta_warm: beta_sched=0.0
        elif epoch>=beta_full: beta_sched=args.beta_max
        else: beta_sched = args.beta_max*(epoch-beta_warm)/max(1,(beta_full-beta_warm))
        # PI on %Tc>300
        frac_300 = float((Tc_hat>300.0).float().mean().item())
        p_hat = ema(p_hat, frac_300, alpha=0.25)
        e = p_set - p_hat
        if p_low <= p_hat <= p_high:
            e_eff=0.0; i_b*=0.9; i_k*=0.9; i_q*=0.9; dq*=0.9
        else:
            e_eff=e
            i_b  = max(-0.30, min(0.30, i_b  + e_eff))
            i_k  = max(-0.30, min(0.30, i_k  + e_eff))
            i_q  = max(-0.50, min(0.50, i_q  + e_eff))
            dq   = -(Kp_q*e_eff + Ki_q*i_q)   # open cohort when % too low
        beta_T = max(0.0, min(beta_cap, beta_sched + (Kp_b*e_eff + Ki_b*i_b)))
        kappa_pi = max(kappa_min, min(kappa_max, kappa_global - (Kp_k*e_eff + Ki_k*i_k)))
        # local κ map (risk-gated) and Tc reward
        u = (p_soft - p_soft.min())/(p_soft.max()-p_soft.min()+1e-6)
        kappa_map = kappa_pi * (1.0 + kappa_unc_w*(u - 0.5))
        kappa_map = torch.clamp(kappa_map, kappa_min, kappa_max)
        kappa_map = gaussian_blur_2d(kappa_map, kappa_sigma_px)
        r_Tc = torch.nn.functional.softplus((Tc_hat - T_target)/(kappa_map + 1e-6))
        # gate quantile (PI on q)
        q_base = q_schedule(epoch)
        q_now = max(q_low, min(q_high, q_base + dq))
        thr = torch.quantile(Tc_hat, q_now)
        r_Tc = r_Tc * (Tc_hat > thr)
        r_Tc = gaussian_blur_2d(r_Tc, 8.0)
        # risk‑gated βT map
        u_blur_T = gaussian_blur_2d(u, beta_sigma_px_T)
        beta_scale_T = torch.clamp(1.0 + beta_unc_gain_T*(0.5 - u_blur_T),
                                   1.0 - beta_unc_span_T, 1.0 + beta_unc_span_T)
        betaT_map = beta_T * beta_scale_T
        # ---- JJ coherence (dynamic RSJ) ----
        slope_b = regression_slope(S_base, G); slope_c = regression_slope(zscore(S_base), zscore(G))
        gE = grad_energy(G)
        # pick CF, steps, interval, smoothing
        CF, RSJ_STEPS, JJ_INTERVAL, JJ_EMA = choose_dynamic_cf(epoch, E, H, W, slope_c, 0.0, frac_300, gE)
        need_jj = (epoch % JJ_INTERVAL == 0)
        YS = float('nan')
        if need_jj:
            Hc, Wc = H//CF, W//CF
            Gc = torch.nn.functional.avg_pool2d(G[None,None], kernel_size=CF, stride=CF).squeeze(0).squeeze(0)
            Ic_x, Ic_y = link_Ic_from_G(Gc, scale=IC_SCALE)
            phi = torch.zeros((Hc, Wc), device=device)
            Iext = torch.zeros((Hc, Wc), device=device); Iext[:,0]+=TRAIN_BIAS; Iext[:,-1]-=TRAIN_BIAS
            phi, ok, nsteps = rsj_relax(phi, Ic_x, Ic_y, Iext, steps=RSJ_STEPS, eta=0.15, tol=6e-4, pbc_y=PBC_Y)
            dpx = (phi[:, :-1] - phi[:, 1:]).abs().max().item()
            dpy = (phi[:-1, :] - phi[1:, :]).abs().max().item()
            phi_max = max(dpx, dpy)
            # adaptive bias
            if ok and (phi_max < PHI_WARN) and (nsteps < 0.5*RSJ_STEPS): TRAIN_BIAS = min(BIAS_MAX, TRAIN_BIAS*BIAS_UP)
            elif (not ok) or (phi_max > PHI_CRIT): TRAIN_BIAS = max(BIAS_MIN, TRAIN_BIAS*BIAS_DOWN)
            _, Jx, Jy = rsj_grad(phi, Ic_x, Ic_y, Iext, pbc_y=PBC_Y)
            SJJc = node_activity_from_J(Jx, Jy, Hc, Wc)
            # ROI gate on coarse grid
            hot_c = torch.nn.functional.avg_pool2d( (betaT_map * zscore(r_Tc))[None,None],
                                                    kernel_size=CF, stride=CF).squeeze(0).squeeze(0)
            hot_c = zscore(hot_c); roi_thr = torch.quantile(hot_c, 0.85)
            roi_mask = gaussian_blur_2d((hot_c > roi_thr).float(), 1.0)
            SJJc = SJJc * (0.2 + 0.8*roi_mask)
            # upsample + EMA
            SJJ_new = torch.nn.functional.interpolate(SJJc[None,None], size=(H,W), mode='bilinear', align_corners=False).squeeze(0).squeeze(0)
            SJJ = (1.0 - JJ_EMA) * SJJ_prev + JJ_EMA * SJJ_new; SJJ_prev = SJJ
            YS = twist_stiffness(Gc.detach(), theta=0.05)
        else:
            SJJ = SJJ_prev
        # JJ weighting schedule + risk gating
        if epoch<betaJ_warm: betaJ_sched=0.0
        elif epoch>=betaJ_full: betaJ_sched=betaJ_max
        else: betaJ_sched = betaJ_max*(epoch-betaJ_warm)/max(1,(betaJ_full-betaJ_warm))
        u_blur_J = gaussian_blur_2d(u, beta_sigma_px_J)
        beta_scale_J = torch.clamp(1.0 + beta_unc_gain_J*(0.5 - u_blur_J),
                                   1.0 - beta_unc_span_J, 1.0 + beta_unc_span_J)
        betaJ_map = betaJ_sched * beta_scale_J
        # ---- Build S_t and ARP step ----
        S_t = zscore(S_base) + betaT_map*zscore(r_Tc) + betaJ_map*zscore(SJJ)
        if sigma>0:
            n = gaussian_blur_2d(torch.randn((H,W), device=device), noise_sigma_px)
            S_t = S_t + sigma * (n / (n.std() + 1e-6))
        if epoch<=noise_cut: alpha,D = alpha_w,D_w
        elif epoch<=int(0.75*E): alpha,D = alpha_s,D_s
        else: alpha,D = alpha_f,D_f
        arp_step_kernel[grid](S_t, G, H, W, alpha, mu, dt, D, K, BLOCK_H=16, BLOCK_W=16)
        # metrics & logs
        Tc95 = torch.quantile(Tc_hat,0.95).item()
        slope_base = regression_slope(S_base, G)
        slope_curr = regression_slope(S_t, G)
        if (epoch%20==0) or (epoch in [noise_cut, int(0.75*E), E-1]):
            print(f"ep {epoch:3d} | slope_base={slope_base:6.3f} | slope_curr={slope_curr:6.3f} "
                  f"| G_mean={G.mean().item():7.4f} | Tc95={Tc95:6.1f}K | %Tc>300={100*frac_300:5.2f}% (EMA {100*p_hat:5.2f}%) "
                  f"| β_T={beta_T:4.2f} | q_base={q_base:4.2f} q_PI={q_now:4.2f} | κ={kappa_pi:5.1f}K "
                  f"| CF={CF} JJint={JJ_INTERVAL} | gradE={gE:6.4f} | Ys~{YS if not math.isnan(YS) else 0.0:.3f}")
        if writer:
            writer.writerow([epoch, slope_base, slope_curr, float(G.mean().item()), Tc95, frac_300, p_hat,
                             beta_T, betaJ_sched, q_base, q_now, TRAIN_BIAS, CF, RSJ_STEPS, JJ_INTERVAL, gE, (YS if not math.isnan(YS) else 0.0)])
        if args.frames and (epoch%args.frame_interval==0 or epoch==E-1):
            g = G.detach().clamp_min(0).cpu().numpy()
            vmax = np.percentile(g,99.5); plt.imsave(os.path.join(args.frames,f"G_{epoch:04d}.png"),
                                                      np.clip(g/(vmax+1e-6),0,1), cmap='turbo')
        if viewer and (epoch%20==0 or epoch==E-1):
            g = G.detach().clamp_min(0).cpu().numpy(); vmax = np.percentile(g,99.5)
            imG.set_data(np.clip(g/(vmax+1e-6),0,1)); tc = Tc_hat.detach().cpu().numpy(); imTc.set_data(tc)
            for c in list(axs[1].collections): c.remove()
            axs[1].contour(tc, levels=[300.0], linewidths=1.0, colors='cyan'); plt.pause(0.001)
    if writer: csvf.close()
    print("Done.")

if __name__ == "__main__":
    main()