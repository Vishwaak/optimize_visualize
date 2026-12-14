#!/usr/bin/env python3
"""
=================================================================================================
cbf_core8.py  —  Dual-kinematic Control Barrier Function (CBF) Safety Filter Core
@authors    : JASON STEPHANE | SILAS AGBAJE | UTARI - AIS
DESCRIPTION:
    This file contains the core mathematical optimization solvers for the RB-Kairos safety 
    filter. It takes desired joystick velocities and active obstacle points, and uses a 
    Quadratic Program (QP) to compute the closest possible safe velocity vector.

    It supports two kinematic models:
      1. Holonomic (3D): Solves over [vx, vy, angular_w]
      2. Unicycle (2D): Solves over [vx, angular_w], forcing vy = 0

    It supports two barrier evaluation modes:
      1. Point-distance: Standard circular Euclidean distance.
      2. BP-SDF: Shape-aware rectangular footprint evaluation using Bernstein Polynomials.

INSTALLATION & DEPENDENCIES:
    This script relies on numpy for matrix math and quadprog for solving the QP.
    To install the required dependencies on Ubuntu/ROS Noetic, run:
    
        sudo apt-get update
        sudo apt-get install python3-pip
        pip3 install numpy quadprog --break-system-packages

USAGE:
    This file is not meant to be run directly as a ROS node. It is a mathematical library 
    imported by 'cbf_joy_kairos_ros1.py'. (You can run it directly to execute the self-tests 
    at the bottom of the file).
=================================================================================================
"""

import math
import json
import os
from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np
import quadprog


# -------------------------------------------------------------------------------------------------
# Configuration bundle
# -------------------------------------------------------------------------------------------------
@dataclass
class CBFParams:
    """
    Data class holding all tunable parameters for the Control Barrier Function.
    These are typically populated from ROS parameters in the main wrapper node.
    """
    # ---- Core CBF ----
    alpha: float = 1.0             # Class-K gain determining how aggressively the robot stops (grad_h * u >= -alpha * h)
    d_safe: float = 0.4           # Safety radius for point-distance mode (in meters)
    
    # ---- Shared slack (distance_multi_slack) ----
    p_slack: float = 4.0          # Quadratic penalty weight on the shared slack variable epsilon
    
    # ---- Weighted slack (distance_multi_slack_weighted) ----
    p_base: float = 5.0           # Base weight for per-obstacle slack penalty: penalty_i = p_base / (h_i + eta_w)^2
    eta_w: float = 0.05           # Regularizer to prevent division-by-zero when barrier h approaches 0
    
    # ---- BP-SDF shape-aware barrier ----
    barrier_mode: str = 'point'   # Evaluation mode: 'point' (circular) or 'bpsdf' (shape-aware footprint)
    sdf_margin: float = 0.01      # Extra safety clearance added beyond the fitted BP-SDF shape (in meters)
    sdf_config_path: str = ''     # Absolute file path to the 'bp_sdf_coeffs.json' configuration file
    
    # ---- Angular velocity cost ----
    w_weight: float = 0.5         # QP penalty cost on angular velocity (w) deviation. >1 = prefers clipping translation over rotation
    
    # ---- Adaptive angular clamping ----
    omega_clamp: bool = True      # Toggle dynamic proximity-based angular velocity bounds
    omega_max: float = 1.0        # Maximum allowed angular velocity (rad/s) in wide open free space
    omega_h_free: float = 0.15    # Barrier distance (meters) above which full omega_max is allowed
    omega_h_lock: float = 0.02    # Barrier distance (meters) below which omega is clamped to near-zero
    omega_min_frac: float = 0.05  # Minimum fraction of omega allowed at h_lock (prevents mathematical lockup)
    
    # ---- Size normalization ----
    robot_char_size: float = 0.0  # Characteristic size of the robot (half_x + half_y). 0 = disabled.
    
    # ---- Kinematic model ----
    kinematic_model: str = 'holonomic'  # Type of robot chassis: 'holonomic' (3 DoF) or 'unicycle' (2 DoF)


# -------------------------------------------------------------------------------------------------
# BP-SDF runtime evaluator
# -------------------------------------------------------------------------------------------------
class BPSDFEvaluator:
    """
    Loads fitted Bernstein polynomial SDF coefficients from a JSON file and evaluates 
    the barrier function value (h) and its spatial gradients at given query points.
    Loaded once at startup to prevent file I/O latency during real-time control loops.
    """

    def __init__(self, config_path: str):
        with open(config_path, 'r') as f:
            cfg = json.load(f)
        self.degree = int(cfg['degree'])
        self.w = np.array(cfg['coefficients'], dtype=np.float64)
        self.domain = (tuple(cfg['domain']['x']), tuple(cfg['domain']['y']))
        self.robot_width = cfg['robot_width']
        self.robot_length = cfg['robot_length']
        d1 = self.degree + 1
        assert len(self.w) == d1 * d1, f"Expected {d1*d1} coeffs, got {len(self.w)}"

    def evaluate(self, px: float, py: float) -> Tuple[float, float, float]:
        """
        Evaluate BP-SDF at a single point (px, py) in the robot body frame.

        Args:
            px, py: X and Y coordinates of the obstacle relative to the robot center.
            
        Returns:
            value: The SDF value (positive = safe/outside robot, negative = collision).
            grad_x, grad_y: The spatial gradients (derivatives) of the SDF at that point.
        """
        px_a = np.array([px], dtype=np.float64)
        py_a = np.array([py], dtype=np.float64)

        (xmin, xmax), (ymin, ymax) = self.domain
        tx = np.clip((px_a - xmin) / (xmax - xmin), 0, 1)
        ty = np.clip((py_a - ymin) / (ymax - ymin), 0, 1)

        d = self.degree
        d1 = d + 1

        # --- 1D Bernstein basis and derivatives ---
        Bx = self._bernstein_1d(tx, d)           # (1, d1)
        By = self._bernstein_1d(ty, d)
        dBx = self._bernstein_1d_deriv(tx, d, Bx_lower=self._bernstein_1d(tx, d - 1))
        dBy = self._bernstein_1d_deriv(ty, d, Bx_lower=self._bernstein_1d(ty, d - 1))

        dtx_dpx = 1.0 / (xmax - xmin)
        dty_dpy = 1.0 / (ymax - ymin)

        # --- Tensor product + gradient in one pass ---
        value = 0.0
        grad_x = 0.0
        grad_y = 0.0
        for i in range(d1):
            for j in range(d1):
                wij = self.w[i * d1 + j]
                bx_i = Bx[0, i]
                by_j = By[0, j]
                value += wij * bx_i * by_j
                grad_x += wij * dBx[0, i] * by_j * dtx_dpx
                grad_y += wij * bx_i * dBy[0, j] * dty_dpy

        return float(value), float(grad_x), float(grad_y)

    @staticmethod
    def _bernstein_1d(t, degree):
        """Evaluate all Bernstein basis polynomials at parameter t."""
        n = degree
        k = np.arange(n + 1)
        from math import comb
        binom = np.array([comb(n, ki) for ki in k], dtype=np.float64)
        T = t[:, None]
        return binom[None, :] * (T ** k[None, :]) * ((1 - T) ** (n - k)[None, :])

    @staticmethod
    def _bernstein_1d_deriv(t, degree, Bx_lower):
        """Derivative of Bernstein basis. Uses pre-computed degree-(n-1) basis."""
        n = degree
        deriv = np.zeros((len(t), n + 1))
        for k in range(n + 1):
            if k > 0:
                deriv[:, k] += n * Bx_lower[:, k - 1]
            if k < n:
                deriv[:, k] -= n * Bx_lower[:, k]
        return deriv


# -------------------------------------------------------------------------------------------------
# Singleton SDF loader cache
# -------------------------------------------------------------------------------------------------
_sdf_cache: dict = {}

def _get_sdf_evaluator(config_path: str) -> BPSDFEvaluator:
    """Ensures the SDF JSON file is only loaded once per process to save CPU time."""
    if config_path not in _sdf_cache:
        _sdf_cache[config_path] = BPSDFEvaluator(config_path)
    return _sdf_cache[config_path]


# -------------------------------------------------------------------------------------------------
# Core Barrier Computation
# -------------------------------------------------------------------------------------------------
def compute_barrier(cx: float, cy: float, p: CBFParams, margin_override: Optional[float] = None) -> Tuple[float, float, float, float, float]:
    """
    THE SINGLE INTEGRATION POINT for evaluating safety distances.
    Given an obstacle point (cx, cy) in the robot's base_link frame, this function 
    computes the safety barrier 'h' and its gradients based on the selected mode.

    Modes:
      'point' : rho = ||p||, h = rho - d_safe, grad = -p/||p||, gw = 0
      'bpsdf' : sdf = Psi(p)^T w, h = sdf - margin, grad = del(Psi(p)^T w)

    Args:
        cx, cy: Obstacle coordinates in the robot's base_link frame.
        p: CBFParams configuration object.
        margin_override: If given, replaces the safety margin used for THIS obstacle only
            -- p.d_safe in 'point' mode, or p.sdf_margin in 'bpsdf' mode (both the in-domain
            SDF path and the out-of-domain point-distance fallback). Lets a caller give one
            specific obstacle (e.g. a vision-based human detection) a tighter safety margin
            than the rest, without touching global CBFParams. None = use the global default.

    Returns:
        rho: Euclidean distance from robot center to obstacle (used for logging/haptics).
        h: Barrier function value (positive = safe, negative = collision).
        gx, gy: Gradients of 'h' w.r.t robot translational velocity.
        gw: Gradient of 'h' w.r.t robot angular velocity.
    """
    rho = math.hypot(cx, cy)
    if rho < 1e-9:
        return (0.0, 0.0, 0.0, 0.0, 0.0)

    if p.barrier_mode == 'bpsdf':
        if not p.sdf_config_path:
            raise ValueError("barrier_mode='bpsdf' but sdf_config_path is empty")
        sdf = _get_sdf_evaluator(p.sdf_config_path)
        margin = margin_override if margin_override is not None else p.sdf_margin

        # --- Domain-boundary check ---
        # The Bernstein basis clips out-of-domain points to the domain edge,
        # producing wrong SDF values AND wrong gradients.
        # Fall back to point-distance for obstacles outside the fitted domain.
        (xmin, xmax), (ymin, ymax) = sdf.domain
        domain_margin = 0.01  # small tolerance
        if cx < xmin + domain_margin or cx > xmax - domain_margin or \
           cy < ymin + domain_margin or cy > ymax - domain_margin:
            
            # Outside the reliable region: use point-distance with shape-aware d_safe.
            angle = math.atan2(cy, cx)
            hw = sdf.robot_width / 2.0
            hl = sdf.robot_length / 2.0
            cos_a, sin_a = abs(math.cos(angle)), abs(math.sin(angle))
            if cos_a > 1e-9 and sin_a > 1e-9:
                r_eff = min(hw / cos_a, hl / sin_a)
            elif cos_a > 1e-9:
                r_eff = hw / cos_a
            else:
                r_eff = hl / sin_a
            r_eff = min(r_eff, math.hypot(hw, hl))  # cap at corner distance
            h = rho - r_eff - margin
            gx = -cx / rho
            gy = -cy / rho
            gw = 0.0  # point-distance angular gradient is identically zero
            return (rho, h, gx, gy, gw)

        sdf_val, sdf_gx, sdf_gy = sdf.evaluate(cx, cy)
        h = sdf_val - margin
        gx = -sdf_gx
        gy = -sdf_gy
        # Angular gradient: gw = -gx*cy + gy*cx
        gw = -gx * cy + gy * cx
    else:
        # Original point-distance mode
        margin = margin_override if margin_override is not None else p.d_safe
        h = rho - margin
        gx = -cx / rho
        gy = -cy / rho
        gw = 0.0

    return (rho, h, gx, gy, gw)


# -------------------------------------------------------------------------------------------------
# Diagnostics Structure
# -------------------------------------------------------------------------------------------------
@dataclass
class CBFResult:
    """
    Data structure containing the final outputs from the QP solver.
    This is passed back to the ROS node to command the motors and publish logs.
    """
    vx: float
    vy: float
    wz: float                              # Filtered/safe angular velocity
    intervened: bool                       # True if the solver had to alter the human's input
    rho: float | None
    h: float | None
    psi: float | None
    constraint_lhs: float | None
    constraint_ok: bool | None             # True if the safety constraints were successfully met
    vsafe_align: float | None
    grad_h_norm: float | None
    n_obstacles: int | None = None         # Number of obstacles processed in the QP
    n_active: int | None = None            # Number of obstacles actively restricting velocity
    eps: float | None = None               # The magnitude of the slack variable used (if any)


# -------------------------------------------------------------------------------------------------
# QP Matrix Builders
# -------------------------------------------------------------------------------------------------
def _build_qp_components(obstacle_points, p: CBFParams):
    """
    Shared helper for all multi-obstacle filters. Iterates over all LiDAR points, 
    evaluates the barrier, and builds the constraint arrays for the Quadprog solver.

    Each entry in obstacle_points is either:
      (cx, cy)                              -- uses the global p.d_safe/p.sdf_margin and p.alpha
      (cx, cy, margin_override, alpha_override)  -- overrides the safety margin and/or class-K
                                                     gain for THIS obstacle only. Either override
                                                     may be None to fall back to the global value.
    This lets one specific obstacle (e.g. a vision-based human detection) get a tighter
    margin or a faster-reacting alpha than ordinary LiDAR points, without a global change.

    Returns:
        diag: List of (rho, h, gx, gy, gw, alpha_i) for each obstacle -- alpha_i is the
              per-obstacle class-K gain actually used for that obstacle's constraint.
        grad_cols: List of gradient vectors formatted for the chosen kinematic model.
        b_list: List of -alpha_i*h constraint limits.
        n_ctrl: Number of control variables (2 for unicycle, 3 for holonomic).
    """
    unicycle = (p.kinematic_model == 'unicycle')
    n_ctrl = 2 if unicycle else 3

    diag = []
    grad_cols = []
    b_list = []

    for obs in obstacle_points:
        if len(obs) == 2:
            cx, cy = obs
            margin_i, alpha_i = None, p.alpha
        else:
            cx, cy, margin_i, alpha_i = obs
            alpha_i = alpha_i if alpha_i is not None else p.alpha

        rho, h, gx, gy, gw = compute_barrier(cx, cy, p, margin_override=margin_i)
        if rho < 1e-9:
            return None
        diag.append((rho, h, gx, gy, gw, alpha_i))
        if unicycle:
            grad_cols.append([gx, gw])            # 2D: [v, w] — drops lateral 'gy'
        else:
            grad_cols.append([gx, gy, gw])         # 3D: [vx, vy, w]
        b_list.append(-alpha_i * h)

    return (diag, grad_cols, b_list, n_ctrl)


def _make_vdes(vdes_x, vdes_y, vdes_wz, p: CBFParams):
    """Formats the human's desired joystick vector based on the kinematic model."""
    if p.kinematic_model == 'unicycle':
        return np.array([float(vdes_x), float(vdes_wz)])    # [v, w]
    else:
        return np.array([float(vdes_x), float(vdes_y), float(vdes_wz)])  # [vx, vy, w]


def _make_cost(vdes, ww, p: CBFParams):
    """
    Builds the QP cost matrix G and linear term 'a'. 
    This creates the mathematical objective: "minimize the difference between safe speed and human speed".
    """
    if p.kinematic_model == 'unicycle':
        G = np.diag([2.0, 2.0 * ww])
        a = np.array([2.0 * vdes[0], 2.0 * ww * vdes[1]])
    else:
        G = np.diag([2.0, 2.0, 2.0 * ww])
        a = np.array([2.0 * vdes[0], 2.0 * vdes[1], 2.0 * ww * vdes[2]])
    return G, a


def _extract_result(sol_v, vdes_x, vdes_y, vdes_wz, p: CBFParams):
    """Parses the raw output vector from the Quadprog solver back into discrete velocities."""
    if p.kinematic_model == 'unicycle':
        vfx = float(sol_v[0])
        vfy = 0.0                                 # Unicycle cannot move laterally
        wfz = float(sol_v[1])
        intervened = not (abs(vfx - vdes_x) < 1e-9 and abs(wfz - vdes_wz) < 1e-9)
    else:
        vfx = float(sol_v[0])
        vfy = float(sol_v[1])
        wfz = float(sol_v[2])
        intervened = not (abs(vfx - vdes_x) < 1e-9 and abs(vfy - vdes_y) < 1e-9
                          and abs(wfz - vdes_wz) < 1e-9)
    return vfx, vfy, wfz, intervened


def _check_constraints(diag, vfx, vfy, wfz, constraint_tol, p: CBFParams):
    """Verifies that the generated safe velocities mathematically satisfy all barrier constraints.
    Uses each obstacle's own alpha_i (its class-K gain, possibly overridden per-obstacle) rather
    than a single global value, so this matches exactly what the QP was actually built with."""
    n_active = 0
    constraint_ok = True
    for (rho, h, gx, gy, gw, alpha_i) in diag:
        if p.kinematic_model == 'unicycle':
            dot = gx * vfx + gw * wfz
        else:
            dot = gx * vfx + gy * vfy + gw * wfz
        if dot + alpha_i * h < -constraint_tol:
            constraint_ok = False
        if abs(dot - (-alpha_i * h)) < 1e-4:
            n_active += 1
    return constraint_ok, n_active


def _omega_bound(h_min: float, p: CBFParams) -> float:
    """
    Computes a dynamic maximum rotation speed based on how close the nearest obstacle is.
    Smoothly interpolates between omega_max (open space) and omega_min_frac (near collision)
    using a cubic Hermite ramp to prevent jarring speed jumps.
    """
    if not p.omega_clamp:
        return float('inf')

    h = max(h_min, 0.0)
    if h >= p.omega_h_free:
        frac = 1.0
    elif h <= p.omega_h_lock:
        frac = p.omega_min_frac
    else:
        # Cubic Hermite smoothstep interpolation
        t = (h - p.omega_h_lock) / (p.omega_h_free - p.omega_h_lock)
        t = max(0.0, min(1.0, t))
        s = 3.0 * t * t - 2.0 * t * t * t
        frac = p.omega_min_frac + (1.0 - p.omega_min_frac) * s

    return p.omega_max * frac


# -------------------------------------------------------------------------------------------------
# Solver 1: Hard QP (No Slack)
# -------------------------------------------------------------------------------------------------
def cbf_filter_multi(vdes_x, vdes_y, obstacle_points, p: CBFParams,
                     vdes_wz: float = 0.0, constraint_tol: float = 1e-6) -> CBFResult:
    """
    Strict hard constraint solver. Does not use slack variables.
    Warning: May throw infeasibility errors if the robot is completely boxed in.
    """
    if not obstacle_points:
        vy_out = float(vdes_y) if p.kinematic_model != 'unicycle' else 0.0
        return CBFResult(vdes_x, vy_out, vdes_wz, False, None, None, None, None, None, None, None,
                         n_obstacles=0, n_active=0)

    qp = _build_qp_components(obstacle_points, p)
    if qp is None:
        return CBFResult(0.0, 0.0, 0.0, True, 0.0, None, None, None, None, None, None,
                         n_obstacles=len(obstacle_points), n_active=None)
    diag, grad_cols, b_list, n_ctrl = qp

    ww = p.w_weight if p.w_weight > 0 else 1.0
    vdes = _make_vdes(vdes_x, vdes_y, vdes_wz, p)
    G, a = _make_cost(vdes, ww, p)
    C = np.array(grad_cols).T
    b = np.array(b_list)

    try:
        sol = quadprog.solve_qp(G, a, C, b, 0)
        v = sol[0]
    except ValueError:
        # If the solver crashes (e.g., completely trapped), halt the robot.
        return CBFResult(0.0, 0.0, 0.0, True, None, None, None, None, False, None, None,
                         n_obstacles=len(diag), n_active=None)

    vfx, vfy, wfz, intervened = _extract_result(v, vdes_x, vdes_y, vdes_wz, p)
    constraint_ok, n_active = _check_constraints(diag, vfx, vfy, wfz, constraint_tol, p)

    return CBFResult(vfx, vfy, wfz, intervened,
                     min(d[0] for d in diag), min(d[1] for d in diag), None,
                     None, constraint_ok, None, 1.0,
                     n_obstacles=len(diag), n_active=n_active)


# -------------------------------------------------------------------------------------------------
# Solver 2: Shared-Slack QP
# -------------------------------------------------------------------------------------------------
def cbf_filter_multi_slack(vdes_x, vdes_y, obstacle_points, p: CBFParams,
                           vdes_wz: float = 0.0, constraint_tol: float = 1e-6) -> CBFResult:
    """
    Solves the QP using a single shared slack variable (epsilon) across all obstacles.
    This guarantees a mathematical solution even in highly cluttered spaces by allowing 
    a minor, penalized violation of the barrier.
    """
    if not obstacle_points:
        vy_out = float(vdes_y) if p.kinematic_model != 'unicycle' else 0.0
        return CBFResult(vdes_x, vy_out, vdes_wz, False, None, None, None, None, None, None, None,
                         n_obstacles=0, n_active=0, eps=0.0)

    qp = _build_qp_components(obstacle_points, p)
    if qp is None:
        return CBFResult(0.0, 0.0, 0.0, True, 0.0, None, None, None, None, None, None,
                         n_obstacles=len(obstacle_points), n_active=None, eps=None)
    diag, grad_cols, b_list_raw, n_ctrl = qp

    ww = p.w_weight if p.w_weight > 0 else 1.0
    vdes = _make_vdes(vdes_x, vdes_y, vdes_wz, p)
    G_vel, a_vel = _make_cost(vdes, ww, p)

    # Extend cost matrix with the slack variable: x = [vx, vy, w, eps]
    nvars = n_ctrl + 1
    G = np.zeros((nvars, nvars))
    G[:n_ctrl, :n_ctrl] = G_vel
    G[n_ctrl, n_ctrl] = 2.0 * p.p_slack
    a = np.zeros(nvars)
    a[:n_ctrl] = a_vel

    # Constraints: eps >= 0, then [grad_i, 1] . x >= -alpha*h_i
    cols = [np.zeros(nvars)]
    cols[0][n_ctrl] = 1.0         
    b_list = [0.0]
    for i, gc in enumerate(grad_cols):
        col = np.zeros(nvars)
        col[:n_ctrl] = gc
        col[n_ctrl] = 1.0        # Adding eps softens this specific constraint
        cols.append(col)
        b_list.append(b_list_raw[i])

    C = np.array(cols).T
    b = np.array(b_list)

    try:
        sol = quadprog.solve_qp(G, a, C, b, 0)
        x = sol[0]
    except ValueError:
        return CBFResult(0.0, 0.0, 0.0, True, None, None, None, None, False, None, None,
                         n_obstacles=len(diag), n_active=None, eps=None)

    vfx, vfy, wfz, intervened = _extract_result(x[:n_ctrl], vdes_x, vdes_y, vdes_wz, p)
    eps = max(0.0, float(x[n_ctrl]))

    constraint_ok, n_active = _check_constraints(diag, vfx, vfy, wfz, constraint_tol, p)

    return CBFResult(vfx, vfy, wfz, intervened,
                     min(d[0] for d in diag), min(d[1] for d in diag), None,
                     None, constraint_ok, None, 1.0,
                     n_obstacles=len(diag), n_active=n_active, eps=eps)


# -------------------------------------------------------------------------------------------------
# Solver 3: Per-Obstacle Weighted Slack QP (Primary Active Solver)
# -------------------------------------------------------------------------------------------------
def cbf_filter_multi_slack_weighted(vdes_x, vdes_y, obstacle_points, p: CBFParams,
                                    vdes_wz: float = 0.0, constraint_tol: float = 1e-6) -> CBFResult:
    """
    Advanced QP solver assigning an independent slack variable to every individual obstacle point.
    The penalty weight of each slack variable scales dynamically based on proximity (h).
    This allows the robot to smoothly slide along walls without getting mathematically trapped.
    """
    if not obstacle_points:
        vy_out = float(vdes_y) if p.kinematic_model != 'unicycle' else 0.0
        return CBFResult(vdes_x, vy_out, vdes_wz, False, None, None, None, None, None, None, None,
                         n_obstacles=0, n_active=0, eps=0.0)

    qp = _build_qp_components(obstacle_points, p)
    if qp is None:
        return CBFResult(0.0, 0.0, 0.0, True, 0.0, None, None, None, None, None, None,
                         n_obstacles=len(obstacle_points), n_active=None, eps=None)
    diag, grad_cols, b_list_raw, n_ctrl = qp
    N = len(diag)

    # Normalize omega weight relative to robot size (larger robots penalize rotation more heavily)
    ww = p.w_weight if p.w_weight > 0 else 1.0
    if p.robot_char_size > 0:
        ww = ww * p.robot_char_size   
    vdes = _make_vdes(vdes_x, vdes_y, vdes_wz, p)
    G_vel, a_vel = _make_cost(vdes, ww, p)

    # Apply adaptive angular clamping so cost function doesn't fight the constraints
    h_min = min(d[1] for d in diag)
    wz_bound = _omega_bound(h_min, p)
    if p.omega_clamp:
        clamped_wz_des = max(-wz_bound, min(wz_bound, float(vdes_wz)))
        if p.kinematic_model == 'unicycle':
            vdes[1] = clamped_wz_des
        else:
            vdes[2] = clamped_wz_des
        G_vel, a_vel = _make_cost(vdes, ww, p)

    # Build primary variables: [v...(n_ctrl), eps_1, ..., eps_N]
    nvars = n_ctrl + N
    Gdiag = np.zeros(nvars)
    Gdiag[:n_ctrl] = np.diag(G_vel)
    
    # Calculate proximity-based slack penalties (h closer to 0 = massive penalty)
    for i, (rho, h, gx, gy, gw, alpha_i) in enumerate(diag):
        p_i = p.p_base / (h + p.eta_w) ** 2
        Gdiag[n_ctrl + i] = 2.0 * p_i
    G = np.diag(Gdiag)

    a = np.zeros(nvars)
    a[:n_ctrl] = a_vel

    # Build QP Constraints
    cols, b_list = [], []
    
    # (a) Softened barriers: grad_i . v + eps_i >= -alpha*h_i
    for i, gc in enumerate(grad_cols):
        col = np.zeros(nvars)
        col[:n_ctrl] = gc
        col[n_ctrl + i] = 1.0
        cols.append(col)
        b_list.append(b_list_raw[i])
        
    # (b) All slack variables must be positive (eps_i >= 0)
    for i in range(N):
        col = np.zeros(nvars)
        col[n_ctrl + i] = 1.0
        cols.append(col)
        b_list.append(0.0)
        
    # (c) Apply adaptive angular velocity box constraints: -wz_bound <= wz <= wz_bound
    if p.omega_clamp and wz_bound < float('inf'):
        wz_idx = n_ctrl - 1   
        # wz >= -wz_bound
        col_lo = np.zeros(nvars)
        col_lo[wz_idx] = 1.0
        cols.append(col_lo)
        b_list.append(-wz_bound)
        # -wz >= -wz_bound (which is wz <= wz_bound)
        col_hi = np.zeros(nvars)
        col_hi[wz_idx] = -1.0
        cols.append(col_hi)
        b_list.append(-wz_bound)

    C = np.array(cols).T
    b = np.array(b_list)

    try:
        sol = quadprog.solve_qp(G, a, C, b, 0)
        x = sol[0]
    except ValueError:
        return CBFResult(0.0, 0.0, 0.0, True, None, None, None, None, False, None, None,
                         n_obstacles=N, n_active=None, eps=None)

    vfx, vfy, wfz, intervened = _extract_result(x[:n_ctrl], vdes_x, vdes_y, vdes_wz, p)
    eps_vec = [max(0.0, float(x[n_ctrl + i])) for i in range(N)]
    eps_max = max(eps_vec) if eps_vec else 0.0

    constraint_ok, n_active = _check_constraints(diag, vfx, vfy, wfz, constraint_tol, p)

    return CBFResult(vfx, vfy, wfz, intervened,
                     min(d[0] for d in diag), min(d[1] for d in diag), None,
                     None, constraint_ok, None, 1.0,
                     n_obstacles=N, n_active=n_active, eps=eps_max)


# -------------------------------------------------------------------------------------------------
# Diagnostic Formatting String
# -------------------------------------------------------------------------------------------------
def format_result(r: CBFResult) -> str:
    """Formats the CBFResult object into a clean, human-readable terminal string for debugging."""
    rho_s = f'{r.rho:.3f}' if r.rho is not None else '  n/a'
    h_s   = f'{r.h:+.4f}'  if r.h   is not None else '   n/a'
    psi_s = f'{r.psi:+.4f}' if r.psi is not None else '   n/a'

    if r.n_obstacles is not None:
        act = f'{r.n_active}' if r.n_active is not None else 'STOP'
        eps_s = f' eps={r.eps:.4f}' if r.eps is not None else ''
        multi = f"  obstacles={r.n_obstacles} active={act}{eps_s}\n"
    else:
        multi = ""

    if r.constraint_lhs is not None:
        ok_s = 'OK ' if r.constraint_ok else 'FAIL'
        check = (f"  CHECK  : constraint={r.constraint_lhs:+.4f} [{ok_s}]   "
                 f"vsafe_align={r.vsafe_align:+.4f}   |grad_h|={r.grad_h_norm:.4f}\n")
    elif r.constraint_ok is not None:
        check = f"  CHECK  : all-constraints-ok={r.constraint_ok}\n"
    else:
        check = ""

    return (f"\n  rho: {rho_s}   h(min): {h_s}   Psi: {psi_s}   intervened: {r.intervened}\n"
            f"{multi}{check}"
            f"  vfinal: ({r.vx:+.3f}, {r.vy:+.3f}, wz={r.wz:+.3f})")


# ============================ Self-Test Execution ============================
if __name__ == '__main__':
    """
    Running this file directly in Python executes these self-tests to ensure 
    the optimization matrix builds correctly without relying on ROS.
    """
    p = CBFParams(alpha=1.0, d_safe=0.4, p_slack=50.0, p_base=5.0, eta_w=0.05)

    def row(name, r):
        eps = f"{r.eps:.4f}" if r.eps is not None else "  n/a"
        print(f"    {name:18s} v=({r.vx:+.3f},{r.vy:+.3f}) wz={r.wz:+.3f}  eps={eps}  active={r.n_active}")

    scenarios = [
        ("wide gap",        0.3, 0.0, [(0.5,0.6),(0.5,-0.6)]),
        ("narrow gap",      0.3, 0.0, [(0.3,0.35),(0.3,-0.35)]),
        ("tight gap",       0.3, 0.0, [(0.3,0.25),(0.3,-0.25)]),
        ("boxed in",        0.3, 0.0, [(0.2,0.0),(-0.2,0.0),(0.0,0.2),(0.0,-0.2)]),
    ]
    for name, vx, vy, obs in scenarios:
        print(f"\n--- {name}  (obstacles={len(obs)}) ---")
        row("hard",     cbf_filter_multi(vx, vy, obs, p))
        row("slack",    cbf_filter_multi_slack(vx, vy, obs, p))
        row("weighted", cbf_filter_multi_slack_weighted(vx, vy, obs, p))

    # ---- Dual kinematic comparison ----
    print("\n" + "="*70)
    print("DUAL KINEMATIC: holonomic vs unicycle")
    print("="*70)
    obs = [(0.25, 0.1)]
    for model in ['holonomic', 'unicycle']:
        pp = CBFParams(alpha=1.0, d_safe=0.15, kinematic_model=model)
        r = cbf_filter_multi_slack_weighted(0.3, 0.1, obs, pp, vdes_wz=0.5)
        print(f"  [{model:10s}] v=({r.vx:+.3f},{r.vy:+.3f}) wz={r.wz:+.3f}  eps={r.eps:.4f}")

    # ---- BP-SDF test ----
    sdf_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'bp_sdf_coeffs.json')
    if os.path.exists(sdf_path):
        print("\n" + "="*70)
        print("BP-SDF shape-aware barrier")
        print("="*70)
        p_bpsdf = CBFParams(alpha=1.0, sdf_margin=0.01, barrier_mode='bpsdf',
                            sdf_config_path=sdf_path)
        for label, obs in [("front", [(0.25, 0.0)]), ("corner", [(0.20, 0.15)]),
                           ("side", [(0.0, 0.20)])]:
            rho, h, gx, gy, gw = compute_barrier(obs[0][0], obs[0][1], p_bpsdf)
            r = cbf_filter_multi(0.3, 0.0, obs, p_bpsdf, vdes_wz=0.5)
            print(f"  {label:6s}: h={h:+.4f} gw={gw:+.4f} => "
                  f"v=({r.vx:+.3f},{r.vy:+.3f}) wz={r.wz:+.3f}")
    else:
        print(f"\n(skipping BP-SDF test — {sdf_path} not found)")
        
        
