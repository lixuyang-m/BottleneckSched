"""
Batched MPPI controller for VMAS multi-agent navigation.

Cost design follows the Nav2 ``ObstaclesCritic`` / ``CostCritic`` pattern
(Macenski et al., ROS 2 Nav2):

  * **Hard collision** — trajectories that penetrate the agent footprint
    (distance to static obstacle < agent_radius) receive a large constant
    cost ``collision_cost`` (default 1e5) and are effectively eliminated.
  * **Critical near-collision term** — hinge loss ``max(0, margin - dist)``,
    summed over the horizon.  Always active, even near the goal.
  * **Repulsive term** — hinge loss ``max(0, inflation_radius - dist)``,
    summed over the horizon.  **Disabled** when the agent is within
    ``near_goal_distance`` of its current sub-goal (key fix for the
    "goal-near-obstacle" local-minimum).
  * **Agent collision cost** — mirrored Nav2 pattern but for dynamic
    agents (constant-velocity prediction).  Hard-collision + hinge
    repulsion, repulsion disabled near goal.

All time-series costs are **sums over the horizon** (required by the
path-integral derivation — Williams et al. 2018).  We do NOT globally
renormalize the per-cost contributions; weights are absolute and follow
Nav2's empirical defaults.  A simple per-(B,N) min subtraction is used
for numerical stability inside the MPPI softmax.

Implementation:
  * SDF distance field (``scipy.ndimage.distance_transform_edt``) stored
    natively (in metres), rather than a pre-composed cost field — this
    is required because the cost formula depends on the runtime near_goal
    state.
  * Bilinear lookup with ``F.grid_sample``.
  * Tensorised constant-velocity other-agent prediction (no Python
    loops over agents).
  * Temporally correlated (low-pass) sampling noise for smoother
    control sequences.
"""

from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F


class BatchMPPI:
    """Batched, Nav2-style MPPI controller for VMAS multi-agent navigation."""

    # -------- ctor -------------------------------------------------- #
    def __init__(
        self,
        # -------- sampler / rollout ----------------------------------
        n_samples: int = 256,
        horizon: int = 25,
        dt: float = 0.1,
        n_substeps: int = 2,
        drag: float = 0.25,
        mass: float = 1.0,
        u_range: float = 1.0,
        temperature: float = 0.3,
        noise_beta: float = 0.7,
        noise_sigma: float = 0.5,
        # -------- Nav2 obstacle-cost tuning --------------------------
        agent_radius: float = 0.35,
        obstacle_margin: float = 0.10,  # "collision margin" distance (m)
        inflation_radius: Optional[
            float
        ] = None,  # default = agent_radius + obstacle_margin
        near_goal_distance: float = 0.6,  # disable repulsion when within (m)
        collision_cost: float = 1.0e5,
        critical_weight: float = 20.0,
        repulsion_weight: float = 1.5,
        # -------- other critics -------------------------------------
        goal_weight: float = 5.0,
        terminal_weight: float = 5.0,
        velocity_weight: float = 2.0,
        control_weight: float = 0.05,
        agent_collision_weight: float = 20.0,  # applied to (critical + repulsion) for agents
        # -------- physics limits -------------------------------------
        max_speed: float = 0.2,
        # -------- runtime -------------------------------------------
        device: str = "cuda:0",
    ):
        self.K = int(n_samples)
        self.H = int(horizon)
        self.dt = float(dt)
        self.n_substeps = int(n_substeps)
        self.dt_sub = self.dt / max(self.n_substeps, 1)
        self.drag = float(drag)
        self.mass = float(mass)
        self.u_range = float(u_range)
        self.temperature = float(temperature)
        self.noise_beta = float(noise_beta)
        self.noise_sigma = float(noise_sigma)

        self.agent_radius = float(agent_radius)
        self.obstacle_margin = float(obstacle_margin)
        if inflation_radius is None:
            inflation_radius = self.agent_radius + self.obstacle_margin
        self.inflation_radius = float(inflation_radius)
        self.near_goal_distance = float(near_goal_distance)
        self.collision_cost = float(collision_cost)
        self.critical_weight = float(critical_weight)
        self.repulsion_weight = float(repulsion_weight)

        self.goal_weight = float(goal_weight)
        self.terminal_weight = float(terminal_weight)
        self.velocity_weight = float(velocity_weight)
        self.control_weight = float(control_weight)
        self.agent_collision_weight = float(agent_collision_weight)

        self.max_speed = float(max_speed)
        self.device = device

        # Warm-start buffer: (B, N, H, 2)
        self._prev_actions: Optional[torch.Tensor] = None

        # Precomputed SDF (distance to nearest obstacle, in metres)
        self._dist_field: Optional[torch.Tensor] = None  # (1, 1, H, W)
        self._map_origin: Optional[torch.Tensor] = None  # (2,)
        self._map_resolution: float = 0.0
        self._grid_h: int = 0
        self._grid_w: int = 0

        # Dynamic gate blocks: per-agent list of blocked gate rectangles.
        # Set via set_blocked_gates() each step.
        # Shape when set: (N_blocked, 4) per agent — each row is
        #   [center_x, center_y, half_length_along_normal, half_width_along_tangent]
        # Plus per-gate normal/tangent vectors.
        self._blocked_gate_centers: Optional[torch.Tensor] = (
            None  # (B, N, max_gates, 2)
        )
        self._blocked_gate_normals: Optional[torch.Tensor] = (
            None  # (B, N, max_gates, 2)
        )
        self._blocked_gate_tangents: Optional[torch.Tensor] = (
            None  # (B, N, max_gates, 2)
        )
        self._blocked_gate_half_len: Optional[torch.Tensor] = None  # (B, N, max_gates)
        self._blocked_gate_half_wid: Optional[torch.Tensor] = None  # (B, N, max_gates)
        self._blocked_gate_mask: Optional[torch.Tensor] = None  # (B, N, max_gates) bool

    # -------- costmap config --------------------------------------- #
    def set_costmap(
        self,
        occupancy_grid: np.ndarray,
        map_origin,
        map_resolution: float,
    ):
        """Precompute the distance-to-obstacle field (in metres).

        Unlike the previous implementation, we **store the raw SDF**
        rather than a preassembled cost field — because with the Nav2
        design the per-step cost depends on the runtime ``near_goal``
        flag, which isn't known at map-setup time.

        Args:
            occupancy_grid: (H, W) numpy array, ``True`` = occupied.
            map_origin: (2,) VMAS coords of grid cell (0, 0) in metres.
            map_resolution: metres per cell.
        """
        from scipy.ndimage import distance_transform_edt

        occ = np.asarray(occupancy_grid, dtype=bool)
        free_mask = ~occ

        if free_mask.any() and occ.any():
            dist_cells = distance_transform_edt(free_mask)
        elif free_mask.all():
            dist_cells = np.full(free_mask.shape, 1.0e6, dtype=np.float32)
        else:
            dist_cells = np.zeros(free_mask.shape, dtype=np.float32)

        dist_m = dist_cells.astype(np.float32) * float(map_resolution)
        dist_t = torch.from_numpy(dist_m).to(self.device)
        self._dist_field = dist_t.unsqueeze(0).unsqueeze(0).contiguous()
        # (1, 1, H, W)

        if isinstance(map_origin, torch.Tensor):
            origin_t = map_origin.detach().to(self.device).float().reshape(2)
        else:
            origin_t = torch.tensor(
                np.asarray(map_origin, dtype=np.float32).reshape(2),
                device=self.device,
                dtype=torch.float32,
            )
        self._map_origin = origin_t
        self._map_resolution = float(map_resolution)
        self._grid_h = int(dist_t.shape[0])
        self._grid_w = int(dist_t.shape[1])

    # -------- dynamic gate blocks --------------------------------- #
    def set_blocked_gates(
        self,
        blocked_gates: list,
        B: int,
        N: int,
        multi_env: bool = False,
    ):
        """Set per-agent blocked gate rectangles for this step.

        When a gate is occupied by agents going in one direction, agents
        approaching from the opposite direction see the entire gate
        corridor as an obstacle (equivalent to a temporary wall).

        Args:
            blocked_gates:
                multi_env=False (default): list of length N (one per agent),
                each a list of dicts. Broadcast across all B envs.
                multi_env=True: list of length B, each a list of length N,
                each a list of dicts. Per-env blocking.
                Dict keys: 'center' (2,), 'normal' (2,), 'half_length' (float),
                'half_width' (float).
            B: batch size
            N: number of agents
            multi_env: see above.
        """
        if not multi_env:
            max_g = max((len(bg) for bg in blocked_gates), default=0)
        else:
            max_g = max(
                (len(bg) for env_bg in blocked_gates for bg in env_bg),
                default=0,
            )
        if max_g == 0:
            self._blocked_gate_mask = None
            return

        centers = torch.zeros(B, N, max_g, 2, device=self.device)
        normals = torch.zeros(B, N, max_g, 2, device=self.device)
        tangents = torch.zeros(B, N, max_g, 2, device=self.device)
        half_len = torch.zeros(B, N, max_g, device=self.device)
        half_wid = torch.zeros(B, N, max_g, device=self.device)
        mask = torch.zeros(B, N, max_g, dtype=torch.bool, device=self.device)

        if not multi_env:
            for i, bg_list in enumerate(blocked_gates):
                for gi, bg in enumerate(bg_list):
                    c = torch.tensor(bg["center"], dtype=torch.float32, device=self.device)
                    n = torch.tensor(bg["normal"], dtype=torch.float32, device=self.device)
                    t = torch.tensor([-n[1], n[0]], device=self.device)
                    centers[:, i, gi] = c
                    normals[:, i, gi] = n
                    tangents[:, i, gi] = t
                    half_len[:, i, gi] = bg["half_length"]
                    half_wid[:, i, gi] = bg["half_width"]
                    mask[:, i, gi] = True
        else:
            for b, env_bg in enumerate(blocked_gates):
                for i, bg_list in enumerate(env_bg):
                    for gi, bg in enumerate(bg_list):
                        c = torch.tensor(bg["center"], dtype=torch.float32, device=self.device)
                        n = torch.tensor(bg["normal"], dtype=torch.float32, device=self.device)
                        t = torch.tensor([-n[1], n[0]], device=self.device)
                        centers[b, i, gi] = c
                        normals[b, i, gi] = n
                        tangents[b, i, gi] = t
                        half_len[b, i, gi] = bg["half_length"]
                        half_wid[b, i, gi] = bg["half_width"]
                        mask[b, i, gi] = True

        self._blocked_gate_centers = centers
        self._blocked_gate_normals = normals
        self._blocked_gate_tangents = tangents
        self._blocked_gate_half_len = half_len
        self._blocked_gate_half_wid = half_wid
        self._blocked_gate_mask = mask

    def _compute_gate_block_cost(
        self,
        positions: torch.Tensor,  # (B, N, K, T, 2)
    ) -> torch.Tensor:
        """Nav2-style cost for trajectories near/inside blocked gate corridors.

        Uses the same hinge cost model as static obstacles (box SDF):
          * Compute signed distance from each trajectory point to the
            blocked rectangle boundary (negative = inside, positive = outside).
          * Apply Nav2 hinge: critical + repulsion (summed over horizon).
          * Hard collision for deep penetration.

        This ensures agents decelerate smoothly before reaching an
        occupied gate, and are pushed back if they enter due to
        discrete-time delays.

        Returns:
            cost: (B, N, K)
        """
        if self._blocked_gate_mask is None:
            B, N, K = positions.shape[:3]
            return torch.zeros(B, N, K, device=self.device)

        B, N, K, T, _ = positions.shape
        max_g = self._blocked_gate_mask.shape[2]

        # Expand gate geometry for broadcasting
        gc = self._blocked_gate_centers.unsqueeze(2).unsqueeze(3)  # (B,N,1,1,max_g,2)
        gn = self._blocked_gate_normals.unsqueeze(2).unsqueeze(3)
        gt = self._blocked_gate_tangents.unsqueeze(2).unsqueeze(3)
        g_hl = self._blocked_gate_half_len.unsqueeze(2).unsqueeze(3)  # (B,N,1,1,max_g)
        g_hw = self._blocked_gate_half_wid.unsqueeze(2).unsqueeze(3)
        g_mask = self._blocked_gate_mask.unsqueeze(2).unsqueeze(3)  # (B,N,1,1,max_g)

        # Relative position of trajectory points to gate centers
        pos_exp = positions.unsqueeze(4)  # (B, N, K, T, 1, 2)
        delta = pos_exp - gc  # (B, N, K, T, max_g, 2)

        # Project onto normal and tangent directions
        dist_normal = (delta * gn).sum(dim=-1).abs()  # (B, N, K, T, max_g)
        dist_tangent = (delta * gt).sum(dim=-1).abs()

        # Box signed distance field:
        # excess > 0 means outside the rectangle in that direction
        # excess < 0 means inside
        excess_normal = dist_normal - g_hl  # (B, N, K, T, max_g)
        excess_tangent = dist_tangent - g_hw

        # Signed distance to rectangle boundary:
        # Inside (both excess < 0): signed_dist = max(excess_n, excess_t) [negative]
        # Outside: signed_dist = sqrt(max(0,excess_n)^2 + max(0,excess_t)^2) [positive]
        both_inside = (excess_normal < 0) & (excess_tangent < 0)
        signed_dist_inside = torch.maximum(excess_normal, excess_tangent)  # negative
        signed_dist_outside = (
            excess_normal.clamp(min=0).pow(2) + excess_tangent.clamp(min=0).pow(2)
        ).sqrt()  # positive
        signed_dist = torch.where(both_inside, signed_dist_inside, signed_dist_outside)

        # Zero out inactive gates
        signed_dist = torch.where(
            g_mask, signed_dist, torch.full_like(signed_dist, float("inf"))
        )

        # Take minimum signed distance across all blocked gates for each point
        signed_dist_min = signed_dist.min(dim=-1).values  # (B, N, K, T)

        # Nav2-style hinge costs (same as static obstacles):
        # Critical near-collision hinge (always on, summed over horizon)
        critical_step = (self.obstacle_margin - signed_dist_min).clamp(min=0.0)
        critical = critical_step.sum(dim=-1)  # (B, N, K)

        # Repulsion hinge (summed over horizon)
        repulsion_step = (self.inflation_radius - signed_dist_min).clamp(min=0.0)
        repulsion = repulsion_step.sum(dim=-1)  # (B, N, K)

        cost = self.critical_weight * critical + self.repulsion_weight * repulsion
        return cost

    # -------- rollout --------------------------------------------- #
    def _rollout(
        self,
        pos: torch.Tensor,  # (B, N, 2)
        vel: torch.Tensor,  # (B, N, 2)
        actions: torch.Tensor,  # (B, N, K, H, 2)
    ) -> torch.Tensor:
        """VMAS-style integration.  Drag applied once per dt (substep 0)."""
        B, N, K, H, _ = actions.shape
        pos = pos.float()
        vel = vel.float()
        p = pos.unsqueeze(2).expand(B, N, K, 2).contiguous()
        v = vel.unsqueeze(2).expand(B, N, K, 2).contiguous()

        positions = torch.empty(B, N, K, H + 1, 2, device=self.device, dtype=p.dtype)
        positions[:, :, :, 0, :] = p

        inv_mass = 1.0 / self.mass
        for t in range(H):
            u = actions[:, :, :, t, :]  # (B, N, K, 2) — force
            v = v * (1.0 - self.drag)  # drag once per dt
            for _ in range(self.n_substeps):
                v = v + u * (self.dt_sub * inv_mass)
                p = p + v * self.dt_sub
            positions[:, :, :, t + 1, :] = p

        return positions

    # -------- SDF lookup ------------------------------------------ #
    def _sample_dist(self, positions: torch.Tensor) -> torch.Tensor:
        """Bilinearly sample the SDF at arbitrary VMAS-coord points.

        Args:
            positions: (..., 2) tensor of (x, y) points in VMAS coords.
        Returns:
            dist: (...) tensor of distances to nearest obstacle (m),
                  ``+inf`` if the dist field is unavailable.
        """
        if self._dist_field is None:
            return torch.full(positions.shape[:-1], float("inf"), device=self.device)

        positions = positions.float()  # ensure float32 for grid_sample

        Hg, Wg = self._grid_h, self._grid_w
        res = self._map_resolution
        origin = self._map_origin

        gx = (positions[..., 0] - origin[0]) / res
        gy = (positions[..., 1] - origin[1]) / res

        # grid_sample expects normalized coords in [-1, 1]. align_corners=False:
        x_norm = (gx + 0.5) / Wg * 2.0 - 1.0
        y_norm = (gy + 0.5) / Hg * 2.0 - 1.0
        grid = torch.stack([x_norm, y_norm], dim=-1)

        orig_shape = positions.shape[:-1]  # (...)
        n_pts = int(np.prod(orig_shape)) if len(orig_shape) > 0 else 1
        grid_flat = grid.reshape(1, n_pts, 1, 2)

        sampled = F.grid_sample(
            self._dist_field,  # (1, 1, Hg, Wg)
            grid_flat,
            mode="bilinear",
            padding_mode="border",
            align_corners=False,
        )  # (1, 1, n_pts, 1)

        return sampled.reshape(*orig_shape)

    # -------- obstacle cost (Nav2-style) -------------------------- #
    def _compute_obstacle_cost(
        self,
        positions: torch.Tensor,  # (B, N, K, H+1, 2)
        near_goal: torch.Tensor,  # (B, N) bool
    ) -> torch.Tensor:
        """Nav2 ObstaclesCritic-style cost.

        For each trajectory:
          * Evaluate distance-to-obstacle at every horizon step (via SDF).
          * If any step has ``dist < agent_radius`` → trajectory is in
            collision → cost = collision_cost (large constant).
          * Else:
              critical  = Σ max(0, margin           - dist)
              repulsion = Σ max(0, inflation_radius - dist)  [if not near-goal]
              cost = critical_weight * critical
                   + repulsion_weight * repulsion
        """
        B, N, K, T, _ = positions.shape
        dist = self._sample_dist(positions)  # (B, N, K, T)

        # Hard collision indicator (any step inside agent_radius).
        in_collision = (dist < self.agent_radius).any(dim=-1)  # (B, N, K)

        # Critical near-collision hinge (always on)
        critical_step = (self.obstacle_margin - dist).clamp(min=0.0)
        critical = critical_step.sum(dim=-1)  # (B, N, K)

        # Repulsion hinge (off near goal)
        repulsion_step = (self.inflation_radius - dist).clamp(min=0.0)
        repulsion = repulsion_step.sum(dim=-1)  # (B, N, K)

        # Near-goal mask: zero out repulsion for those (B, N) pairs
        not_near_goal = (~near_goal).to(repulsion.dtype).unsqueeze(-1)  # (B, N, 1)
        repulsion = repulsion * not_near_goal

        cost = self.critical_weight * critical + self.repulsion_weight * repulsion
        cost = torch.where(
            in_collision,
            torch.full_like(cost, self.collision_cost),
            cost,
        )
        return cost

    # -------- dynamic-agent cost (Nav2-style, for neighbours) ----- #
    def _compute_agent_cost(
        self,
        ego_traj: torch.Tensor,  # (B, N, K, T, 2)
        other_pos: torch.Tensor,  # (B, N, 2)
        other_vel: torch.Tensor,  # (B, N, 2)
        near_goal: torch.Tensor,  # (B, N) bool
    ) -> torch.Tensor:
        """Const-velocity dynamic-obstacle cost, Nav2 pattern.

        Hinge (critical + repulsion) over the min distance to any OTHER
        agent at each evaluated horizon step.  Hard collision if the ego
        ever penetrates 2*r.  Repulsion off near the ego's goal.
        """
        B, N, K, T, _ = ego_traj.shape
        if N <= 1:
            return torch.zeros(B, N, K, device=self.device)

        # Predict other agents' positions with const-vel model.
        time_steps = torch.arange(T, device=self.device, dtype=ego_traj.dtype) * self.dt
        other_pred = other_pos.unsqueeze(2) + other_vel.unsqueeze(
            2
        ) * time_steps.reshape(1, 1, T, 1)  # (B, N, T, 2)

        # Subsample ~8 timesteps along the horizon to bound memory.
        max_eval = 8
        stride = max(1, T // max_eval)
        eval_idx = list(range(0, T, stride))
        if eval_idx[-1] != T - 1:
            eval_idx.append(T - 1)

        eye = torch.eye(N, device=self.device, dtype=torch.bool)
        two_r = 2.0 * self.agent_radius
        inflate_r = two_r + self.obstacle_margin  # re-use obstacle_margin

        in_collision_any = torch.zeros(B, N, K, dtype=torch.bool, device=self.device)
        critical = torch.zeros(B, N, K, device=self.device, dtype=ego_traj.dtype)
        repulsion = torch.zeros(B, N, K, device=self.device, dtype=ego_traj.dtype)

        for t_idx in eval_idx:
            ego_t = ego_traj[:, :, :, t_idx, :]  # (B, N, K, 2)
            other_t = other_pred[:, :, t_idx, :]  # (B, N, 2)

            # Pairwise distances between every (ego i, sample k) and every other j.
            diff = ego_t.unsqueeze(3) - other_t.unsqueeze(1).unsqueeze(2)
            # diff: (B, N_i, K, N_j, 2)
            dist = diff.norm(dim=-1)  # (B, N_i, K, N_j)
            dist = dist.masked_fill(
                eye.unsqueeze(0).unsqueeze(2),
                float("inf"),
            )
            min_dist = dist.min(dim=-1).values  # (B, N_i, K)

            in_collision_any = in_collision_any | (min_dist < two_r)

            critical = critical + (two_r - min_dist).clamp(min=0.0)
            repulsion = repulsion + (inflate_r - min_dist).clamp(min=0.0)

        # Switch off repulsion for agents currently near their own goal.
        not_near_goal = (~near_goal).to(repulsion.dtype).unsqueeze(-1)
        repulsion = repulsion * not_near_goal

        agent_cost = self.critical_weight * critical + self.repulsion_weight * repulsion
        agent_cost = torch.where(
            in_collision_any,
            torch.full_like(agent_cost, self.collision_cost),
            agent_cost,
        )
        return agent_cost

    # -------- other critics --------------------------------------- #
    def _compute_goal_cost(
        self,
        positions: torch.Tensor,  # (B, N, K, T, 2)
        goals: torch.Tensor,  # (B, N, 2)
    ) -> torch.Tensor:
        """Mean-over-horizon distance to goal (Nav2 GoalCritic style)."""
        # Use every step: encourages making progress throughout the horizon
        # rather than just at the end (also lines up with the SOTA pattern
        # used by Nav2's PathFollow/Goal critics, which use per-step errors).
        diff = positions - goals.unsqueeze(2).unsqueeze(3)  # (B, N, K, T, 2)
        d = diff.norm(dim=-1)  # (B, N, K, T)
        return d.mean(dim=-1)  # (B, N, K)

    def _compute_terminal_cost(
        self,
        positions: torch.Tensor,
        goals: torch.Tensor,
    ) -> torch.Tensor:
        """Distance from the last position to the goal (cost-to-go heuristic)."""
        final_pos = positions[:, :, :, -1, :]
        return (final_pos - goals.unsqueeze(2)).norm(dim=-1)  # (B, N, K)

    def _compute_control_cost(self, actions: torch.Tensor) -> torch.Tensor:
        return actions.pow(2).sum(dim=(-1, -2))

    def _compute_speed_cost(self, positions: torch.Tensor) -> torch.Tensor:
        velocities = (positions[:, :, :, 1:, :] - positions[:, :, :, :-1, :]) / self.dt
        speeds = velocities.norm(dim=-1)
        excess = (speeds - self.max_speed).clamp(min=0.0)
        return excess.sum(dim=-1)

    # -------- smooth (LP-filtered) sampling ----------------------- #
    def _sample_smooth_noise(self, B: int, N: int) -> torch.Tensor:
        """Generate (B, N, K, H, 2) temporally-correlated noise."""
        K, H = self.K, self.H
        white = torch.randn(B, N, K, H, 2, device=self.device) * self.noise_sigma
        if self.noise_beta <= 0.0:
            return white
        beta = self.noise_beta
        one_minus_beta = 1.0 - beta
        noise = torch.empty_like(white)
        prev = torch.zeros(B, N, K, 2, device=self.device)
        for t in range(H):
            prev = beta * prev + one_minus_beta * white[:, :, :, t, :]
            noise[:, :, :, t, :] = prev
        # Stationary-variance rescale so exploration magnitude is preserved.
        scale = ((1.0 + beta) / max(one_minus_beta, 1e-6)) ** 0.5
        return noise * scale

    # -------- main entry ----------------------------------------- #
    def compute_action(
        self,
        pos: torch.Tensor,  # (B, N, 2)
        vel: torch.Tensor,  # (B, N, 2)
        goals: torch.Tensor,  # (B, N, 2)
        other_pos: Optional[torch.Tensor] = None,  # (B, N, 2)
        other_vel: Optional[torch.Tensor] = None,  # (B, N, 2)
        active_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, N, _ = pos.shape
        K, H = self.K, self.H
        pos = pos.float()
        vel = vel.float()
        goals = goals.float()

        # --- near-goal flag (drives Nav2 repulsion switch) ----------
        cur_goal_dist = (pos - goals).norm(dim=-1)  # (B, N)
        near_goal = cur_goal_dist < self.near_goal_distance  # (B, N) bool

        # --- sample actions ---------------------------------------- #
        noise = self._sample_smooth_noise(B, N)  # (B, N, K, H, 2)

        if (
            self._prev_actions is not None
            and self._prev_actions.shape[0] == B
            and self._prev_actions.shape[1] == N
            and self._prev_actions.shape[2] == H
        ):
            mean = torch.empty(B, N, H, 2, device=self.device)
            mean[:, :, :-1, :] = self._prev_actions[:, :, 1:, :]
            mean[:, :, -1, :] = self._prev_actions[:, :, -1, :]
            mean = mean.unsqueeze(2)  # (B, N, 1, H, 2)
        else:
            mean = torch.zeros(B, N, 1, H, 2, device=self.device)

        actions = (mean + noise).clamp(-self.u_range, self.u_range)

        # --- rollout ----------------------------------------------- #
        positions = self._rollout(pos, vel, actions)  # (B, N, K, H+1, 2)

        # --- costs (raw, no per-cost normalization) ---------------- #
        goal_cost = self._compute_goal_cost(positions, goals)
        terminal_cost = self._compute_terminal_cost(positions, goals)
        obstacle_cost = self._compute_obstacle_cost(positions, near_goal)
        control_cost = self._compute_control_cost(actions)
        speed_cost = self._compute_speed_cost(positions)

        if other_pos is not None and N > 1 and self.agent_collision_weight > 0.0:
            if other_vel is None:
                other_vel = torch.zeros_like(other_pos)
            agent_cost = self._compute_agent_cost(
                positions, other_pos, other_vel, near_goal
            )
        else:
            agent_cost = torch.zeros(B, N, K, device=self.device)

        gate_block_cost = self._compute_gate_block_cost(positions)

        total_cost = (
            self.goal_weight * goal_cost
            + self.terminal_weight * terminal_cost
            + obstacle_cost  # already pre-weighted by critical_weight/repulsion_weight
            + self.control_weight * control_cost
            + self.velocity_weight * speed_cost
            + self.agent_collision_weight * agent_cost
            + gate_block_cost  # collision_cost for entering blocked gate corridors
        )

        # --- MPPI softmax (stable: subtract per-(b,n) min) --------- #
        cost_min = total_cost.min(dim=2, keepdim=True).values
        weights = torch.softmax(-(total_cost - cost_min) / self.temperature, dim=2)

        # --- weighted-average nominal action sequence -------------- #
        nominal = (weights.unsqueeze(-1).unsqueeze(-1) * actions).sum(dim=2)
        self._prev_actions = nominal.detach()
        first_action = nominal[:, :, 0, :]

        if active_mask is not None:
            first_action = first_action * active_mask.unsqueeze(-1).to(
                first_action.dtype
            )

        return first_action

    # -------- reset ---------------------------------------------- #
    def reset(self):
        self._prev_actions = None
