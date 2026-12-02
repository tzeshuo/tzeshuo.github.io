"""
SYDE 572 - Assignment 5: Value Iteration & Q-Learning
Author: Tze Shuo (21291638)

Executes all experiments for Problem 1 (Value Iteration) and Problem 2 (Q-Learning)
using the installed simple_rl framework (neevparikh/simple_rl fork), prints detailed
metrics to stdout, and saves all Pygame GridWorld screenshots and Matplotlib
cumulative reward curves into 5/media/.
"""

import os
os.environ["SDL_VIDEODRIVER"] = "dummy"
os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "hide"

import math
import random
import shutil
import time
from pathlib import Path

if not hasattr(time, "clock"):
    time.clock = time.perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pygame

from simple_rl.tasks import GridWorldMDP
from simple_rl.agents import QLearningAgent, RandomAgent
from simple_rl.planning.ValueIterationClass import ValueIteration
from simple_rl.run_experiments import run_agents_on_mdp
from simple_rl.tasks.grid_world.grid_visualizer import _draw_state
from simple_rl.utils import chart_utils, mdp_visualizer as mdpv

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.dpi": 200,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
})

BASE_DIR = Path(__file__).parent
MEDIA_DIR = BASE_DIR / "media"
RESULTS_DIR = BASE_DIR / "results_tmp"
MEDIA_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

ACTION_CHAR_DICT = {
    "up": "^",
    "down": "v",
    "left": "<",
    "right": ">",
}


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)


def make_vi_mdp(width=4, height=4, init_loc=(1, 1), goal_locs=None, lava_locs=None,
                walls=None, gamma=0.95, slip_prob=0.05):
    """Matches examples/value_iteration_update_viz_example.py MDP construction."""
    return GridWorldMDP(
        width=width,
        height=height,
        init_loc=init_loc,
        goal_locs=[(4, 4)] if goal_locs is None else goal_locs,
        lava_locs=[(4, 3)] if lava_locs is None else lava_locs,
        walls=[(1, 2)] if walls is None else walls,
        gamma=gamma,
        slip_prob=slip_prob,
        lava_cost=1.0,
        step_cost=0.1,
    )


def save_vi_screenshot(mdp, q_act_dict, val_dict, out_path, scr_size=720):
    """
    Renders the exact simple_rl GridWorld Pygame window offscreen and saves to PNG.
    Follows GridWorldMDP.visualize_policy_values + mdp_visualizer._vis_init.
    """
    pygame.init()
    screen = pygame.display.set_mode((scr_size, scr_size))
    cur_state = mdp.get_init_state()
    policy_fn = lambda s: q_act_dict[s]
    value_fn = lambda s: val_dict[s]

    mdpv._vis_init(screen, mdp, _draw_state, cur_state, value=value_fn)
    _draw_state(
        screen,
        mdp,
        cur_state,
        policy=policy_fn,
        value=value_fn,
        action_char_dict=ACTION_CHAR_DICT,
        show_value=False,
        draw_statics=True,
    )
    pygame.display.flip()
    pygame.image.save(screen, str(out_path))
    pygame.quit()


def print_grid_policy_values(mdp, q_act_dict, val_dict):
    """Prints formatted GridWorld state values and best action per cell."""
    for y in range(mdp.height, 0, -1):
        row_cells = []
        for x in range(1, mdp.width + 1):
            if mdp.is_wall(x, y):
                row_cells.append(f"({x},{y}): WALL      ")
            elif (x, y) in mdp.goal_locs:
                row_cells.append(f"({x},{y}): GOAL      ")
            elif (x, y) in mdp.lava_locs:
                row_cells.append(f"({x},{y}): LAVA      ")
            else:
                s = next(st for st in mdp.get_all_agent_states() if st.x == x and st.y == y)
                v = val_dict[s]
                a = ACTION_CHAR_DICT.get(q_act_dict[s], "?")
                row_cells.append(f"({x},{y}): {v:+6.3f} {a} ")
        print("  " + " | ".join(row_cells))


def run_problem_1():
    print("=" * 72)
    print("PROBLEM 1: VALUE ITERATION IN simple_rl")
    print("=" * 72)

    # 1(a) Configured 4x4 GridWorld (default gamma=0.95, delta=0.0001)
    set_seed(42)
    mdp_a = make_vi_mdp(width=4, height=4, init_loc=(1, 1),
                        goal_locs=[(4, 4)], lava_locs=[(4, 3)], walls=[(1, 2)],
                        gamma=0.95, slip_prob=0.05)
    vi_a = ValueIteration(mdp_a, max_iterations=500, delta=0.0001)
    st = time.time()
    num_hist, init_val, q_hists, val_hists = vi_a.run_vi_histories()
    dt = time.time() - st
    print(f"\n[1(a)] 4x4 GridWorld (gamma=0.95, delta=0.0001): iterations={num_hist}, "
          f"init_val={init_val:.4f}, time={dt:.4f}s")
    print_grid_policy_values(mdp_a, q_hists[-1], val_hists[-1])
    save_vi_screenshot(mdp_a, q_hists[-1], val_hists[-1], MEDIA_DIR / "p1_a_gridworld.png")

    # 1(b)(i) Vary gamma in {0.9, 0.7, 0.1, 0.001} with constant delta=0.0001
    print("\n[1(b)(i)] Varying gamma with constant delta=0.0001:")
    gammas = [0.9, 0.7, 0.1, 0.001]
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.2))
    for ax, g in zip(axes, gammas):
        set_seed(42)
        mdp_g = make_vi_mdp(gamma=g)
        vi_g = ValueIteration(mdp_g, max_iterations=500, delta=0.0001)
        st = time.time()
        iters, v0, qh, vh = vi_g.run_vi_histories()
        elapsed = time.time() - st
        print(f"  gamma={g:<5} -> iterations={iters:3d}, V(1,1)={v0:+.4f}, time={elapsed:.4f}s")
        print_grid_policy_values(mdp_g, qh[-1], vh[-1])

        img_path = MEDIA_DIR / f"p1_b_gamma_{str(g).replace('.', '_')}.png"
        save_vi_screenshot(mdp_g, qh[-1], vh[-1], img_path)
        ax.imshow(plt.imread(img_path))
        ax.set_title(f"$\\gamma = {g}$ ({iters} iters)")
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(MEDIA_DIR / "p1_b_gammas_comparison.png")
    plt.close()

    # 1(b)(ii) gamma = 1.0
    print("\n[1(b)(ii)] Running VI with gamma = 1.0 (max_iterations=500, delta=0.0001):")
    set_seed(42)
    mdp_g1 = make_vi_mdp(gamma=1.0)
    vi_g1 = ValueIteration(mdp_g1, max_iterations=500, delta=0.0001)
    st = time.time()
    iters_g1, v0_g1, qh_g1, vh_g1 = vi_g1.run_vi_histories()
    elapsed_g1 = time.time() - st
    print(f"  gamma=1.0 -> iterations={iters_g1}, V(1,1)={v0_g1:+.4f}, time={elapsed_g1:.4f}s")
    print_grid_policy_values(mdp_g1, qh_g1[-1], vh_g1[-1])
    save_vi_screenshot(mdp_g1, qh_g1[-1], vh_g1[-1], MEDIA_DIR / "p1_b_gamma_1.png")

    # Demonstrate non-convergence when step_cost=0 and goal unreachable (or non-terminal loop)
    mdp_no_conv = GridWorldMDP(
        width=4, height=4, init_loc=(1, 1), goal_locs=[(4, 4)], lava_locs=[],
        walls=[(1, 2), (2, 1), (2, 2)], gamma=1.0, slip_prob=0.0,
        step_cost=-0.1, is_goal_terminal=True
    )
    vi_no_conv = ValueIteration(mdp_no_conv, max_iterations=500, delta=0.0001)
    iters_nc, v0_nc, _, _ = vi_no_conv.run_vi_histories()
    print(f"  Non-convergent counterexample (gamma=1.0, positive cycle +0.1/step): "
          f"iterations={iters_nc}, V(1,1)={v0_nc:+.2f}")

    # 1(c) Vary delta in {1, 0.1, 0.01, 0.001, 0.0001} with constant gamma=0.95
    print("\n[1(c)] Varying delta with constant gamma=0.95:")
    deltas = [1.0, 0.1, 0.01, 0.001, 0.0001]
    delta_iters = []
    for d in deltas:
        set_seed(42)
        mdp_d = make_vi_mdp(gamma=0.95)
        vi_d = ValueIteration(mdp_d, max_iterations=500, delta=d)
        st = time.time()
        iters, v0, qh, vh = vi_d.run_vi_histories()
        elapsed = time.time() - st
        delta_iters.append(iters)
        print(f"  delta={d:<6} -> iterations={iters:3d}, V(1,1)={v0:+.6f}, time={elapsed:.4f}s")

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.plot([str(d) for d in deltas], delta_iters, marker="o", linewidth=2.2, color="#176b68")
    for x_i, y_i in enumerate(delta_iters):
        ax.annotate(str(y_i), (x_i, y_i), textcoords="offset points", xytext=(0, 8),
                    ha="center", fontweight="bold")
    ax.set_xlabel("Convergence Threshold $\\delta$")
    ax.set_ylabel("Iterations to Convergence")
    ax.set_title("Problem 1(c): Value Iteration Convergence vs. Threshold $\\delta$ ($\\gamma=0.95$)")
    ax.set_ylim(0, max(delta_iters) + 6)
    ax.grid(True, linestyle=":", alpha=0.5)
    plt.savefig(MEDIA_DIR / "p1_c_delta_iters.png")
    plt.close()

    # 1(d) Trapped agent: 4x4 gridworld, init=(1,1), goal=(4,4), walls=(1,2),(2,1),(2,2), no lava
    print("\n[1(d)] Trapped agent at (1,1) with 3 walls [(1,2), (2,1), (2,2)]:")
    set_seed(42)
    mdp_d_trap = make_vi_mdp(
        width=4, height=4, init_loc=(1, 1), goal_locs=[(4, 4)], lava_locs=[],
        walls=[(1, 2), (2, 1), (2, 2)], gamma=0.95, slip_prob=0.05
    )
    vi_trap = ValueIteration(mdp_d_trap, max_iterations=500, delta=0.0001)
    st = time.time()
    iters_trap, v0_trap, qh_trap, vh_trap = vi_trap.run_vi_histories()
    elapsed_trap = time.time() - st
    s_init = next(s for s in mdp_d_trap.get_all_agent_states() if s.x == 1 and s.y == 1)
    print(f"  iterations={iters_trap}, V(1,1)={vh_trap[-1][s_init]:.6f} (Q_max={v0_trap:.6f}), "
          f"time={elapsed_trap:.4f}s")
    print_grid_policy_values(mdp_d_trap, qh_trap[-1], vh_trap[-1])
    save_vi_screenshot(mdp_d_trap, qh_trap[-1], vh_trap[-1], MEDIA_DIR / "p1_d_trapped.png")

    # 1(e) Gridworld sizes: 5x5, 10x10, 15x15, 20x20, 25x25 with default parameters
    # Defaults from value_iteration_update_viz_example.py:
    # i_loc=(1,1), g_loc=[(3,3)], l_loc=[(3,2)], Walls=[(2,2)], gamma=0.95, slip=0.05, delta=0.0001
    print("\n[1(e)] Scaling & Runtime across grid sizes (default parameters):")
    sizes = [5, 10, 15, 20, 25]
    num_states_list = []
    times_total = []
    times_matrix = []
    times_loop = []
    iters_list = []

    for sz in sizes:
        set_seed(42)
        mdp_e = make_vi_mdp(
            width=sz, height=sz, init_loc=(1, 1),
            goal_locs=[(3, 3)], lava_locs=[(3, 2)], walls=[(2, 2)],
            gamma=0.95, slip_prob=0.05
        )
        vi_e = ValueIteration(mdp_e, max_iterations=500, delta=0.0001)

        t0 = time.perf_counter()
        vi_e._compute_matrix_from_trans_func()
        t1 = time.perf_counter()
        iters, _, _, _ = vi_e.run_vi_histories()
        t2 = time.perf_counter()

        t_matrix = t1 - t0
        t_loop = t2 - t1
        t_total = t2 - t0
        n_states = vi_e.get_num_states()
        num_states_list.append(n_states)
        times_total.append(t_total)
        times_matrix.append(t_matrix)
        times_loop.append(t_loop)
        iters_list.append(iters)
        print(f"  {sz:2d}x{sz:<2d} -> |S|={n_states:3d}, iters={iters:3d}, "
              f"total_time={t_total:.4f}s (sampling={t_matrix:.4f}s, vi_loop={t_loop:.4f}s)")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))
    ax1.plot(num_states_list, times_total, marker="o", linewidth=2.2, color="#176b68", label="Total VI Runtime (s)")
    for ns, tt in zip(num_states_list, times_total):
        ax1.annotate(f"{tt:.3f}s", (ns, tt), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9)
    ax1.set_xlabel("Number of Non-Wall States $|S|$")
    ax1.set_ylabel("Total Time (seconds)")
    ax1.set_title("Total Runtime vs. Number of States $|S|$")
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend()

    ax2.plot(num_states_list, times_matrix, marker="s", linewidth=2.0, color="#2b5c8f", label="Transition Sampling (1000 samples/s,a)")
    ax2.plot(num_states_list, times_loop, marker="^", linewidth=2.0, color="#d95f02", label="Bellman Backup Loop")
    ax2.set_xlabel("Number of Non-Wall States $|S|$")
    ax2.set_ylabel("Component Time (seconds)")
    ax2.set_title("Runtime Breakdown: Sampling vs. Bellman Backups")
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.legend()

    plt.tight_layout()
    plt.savefig(MEDIA_DIR / "p1_e_scaling.png")
    plt.close()


def make_ql_mdp(walls=None):
    """Exact default 10x10 GridWorld maze from examples/q_learning_viz_example.py."""
    default_walls = [
        (2, 1), (3, 1), (4, 1), (10, 1), (6, 2), (7, 2), (8, 2), (9, 2),
        (10, 2), (1, 3), (2, 3), (4, 3), (1, 4), (2, 4), (4, 4), (5, 4),
        (6, 4), (10, 4), (1, 5), (4, 5), (5, 5), (6, 5), (7, 5), (9, 5),
        (10, 5), (1, 6), (4, 6), (5, 6), (6, 6), (7, 6), (8, 6), (9, 6),
        (10, 6), (1, 7), (7, 7), (8, 7), (9, 7), (10, 7), (4, 8), (5, 8),
        (7, 8), (1, 9), (2, 9), (3, 9), (4, 9), (5, 9), (7, 9), (9, 9),
        (10, 9), (1, 10), (2, 10), (3, 10), (9, 10), (10, 10)
    ]
    return GridWorldMDP(
        width=10,
        height=10,
        init_loc=(1, 1),
        goal_locs=[(10, 8)],
        lava_locs=[(9, 1), (8, 5), (2, 5), (8, 3), (1, 8)],
        walls=default_walls if walls is None else walls,
        gamma=0.95,
        slip_prob=0.05,
        lava_cost=1.0,
        step_cost=0.1,
    )


def run_ql_experiment(exp_tag, agents_spec, mdp, episodes=60, steps=200, instances=5):
    """
    Runs simple_rl's run_agents_on_mdp (matching q_learning_viz_example.py -m agent)
    and returns averaged cumulative rewards and 95% confidence intervals per agent.
    """
    exp_dir = RESULTS_DIR / exp_tag
    if exp_dir.exists():
        shutil.rmtree(exp_dir)
    exp_dir.mkdir(parents=True, exist_ok=True)

    set_seed(42)
    rand_agent = RandomAgent(actions=mdp.get_actions())
    agents = [rand_agent]
    for label, kwargs in agents_spec:
        agents.append(QLearningAgent(mdp.get_actions(), name=label, **kwargs))

    run_agents_on_mdp(
        agents,
        mdp,
        episodes=episodes,
        steps=steps,
        instances=instances,
        clear_old_results=True,
        open_plot=False,
        cumulative_plot=True,
        dir_for_plot=str(exp_dir),
        success_reward=1,
    )
    plt.close("all")

    actual_exp_dir = exp_dir / str(mdp)
    agent_names = [a.name for a in agents]
    raw_data = chart_utils.load_data(str(actual_exp_dir), agent_names)
    avg_cum = chart_utils.average_data(raw_data, cumulative=True)
    ci_cum = chart_utils.compute_conf_intervals(raw_data, cumulative=True)

    summary = []
    for name, vals, cis in zip(agent_names, avg_cum, ci_cum):
        clean_name = name.replace("-softmax", "")
        summary.append((clean_name, vals, cis))
        print(f"  [{exp_tag}] {clean_name:<26} -> Final Cumulative Reward (Ep {episodes}): "
              f"{vals[-1]:+8.2f} +/- {cis[-1]:.2f}")
    return summary


def save_cum_reward_plot(series_list, title, out_path, colors=None, dashed_indices=None):
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    palette = colors or ["#4e79a7", "#176b68", "#e15759", "#f28e2b", "#59a14f"]
    markers = ["o", "s", "D", "^", "v"]
    episodes = np.arange(1, len(series_list[0][1]) + 1)
    dashed_set = set(dashed_indices or [])

    for idx, (name, vals, cis) in enumerate(series_list):
        vals_arr = np.array(vals)
        cis_arr = np.array(cis)
        col = palette[idx % len(palette)]
        ls = "--" if idx in dashed_set else "-"
        lw = 2.4 if idx in dashed_set else 2.0
        ax.plot(episodes, vals_arr, label=name, color=col, linewidth=lw, linestyle=ls,
                marker=markers[idx % len(markers)], markevery=6, markersize=5)
        ax.fill_between(episodes, vals_arr - cis_arr, vals_arr + cis_arr,
                        color=col, alpha=0.18)

    ax.set_xlabel("Episode Number")
    ax.set_ylabel("Cumulative Reward")
    ax.set_title(title)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="best")
    plt.savefig(out_path)
    plt.close()


def run_problem_2():
    print("\n" + "=" * 72)
    print("PROBLEM 2: Q-LEARNING IN simple_rl")
    print("=" * 72)

    # First render the default 10x10 maze with VI policy for reference
    mdp_ref = make_ql_mdp()
    vi_ref = ValueIteration(mdp_ref, max_iterations=500, delta=0.0001)
    _, _, qh_ref, vh_ref = vi_ref.run_vi_histories()
    save_vi_screenshot(mdp_ref, qh_ref[-1], vh_ref[-1], MEDIA_DIR / "p2_maze_reference.png")

    # 2(b) Vary epsilon in {0.01, 0.5, 0.99, 1.0, 0.0} (default alpha=0.2, gamma=0.95)
    print("\n[2(b)] Varying epsilon (default alpha=0.2, gamma=0.95):")
    s_eps_main = run_ql_experiment(
        "eps_main",
        [
            ("Q-learning (eps=0.01)", dict(epsilon=0.01, alpha=0.2, gamma=0.95)),
            ("Q-learning (eps=0.5)", dict(epsilon=0.5, alpha=0.2, gamma=0.95)),
            ("Q-learning (eps=0.99)", dict(epsilon=0.99, alpha=0.2, gamma=0.95)),
        ],
        make_ql_mdp(),
    )
    save_cum_reward_plot(
        s_eps_main,
        "Problem 2(b): Cumulative Reward for $\\varepsilon \\in \\{0.01, 0.5, 0.99\\}$ vs. Random Agent",
        MEDIA_DIR / "p2_b_epsilon_main.png",
    )

    s_eps_ext = run_ql_experiment(
        "eps_extreme",
        [
            ("Q-learning (eps=0.0)", dict(epsilon=0.0, alpha=0.2, gamma=0.95)),
            ("Q-learning (eps=1.0)", dict(epsilon=1.0, alpha=0.2, gamma=0.95)),
            ("Q-learning (default eps=0.1)", dict(epsilon=0.1, alpha=0.2, gamma=0.95)),
        ],
        make_ql_mdp(),
    )
    save_cum_reward_plot(
        s_eps_ext,
        "Problem 2(b)(i)-(ii): Extreme Exploration ($\\varepsilon = 0.0$ vs. $\\varepsilon = 1.0$)",
        MEDIA_DIR / "p2_b_epsilon_extreme.png",
    )

    # 2(c) Vary alpha in {0.01, 0.5, 0.99} (default epsilon=0.1, gamma=0.95)
    print("\n[2(c)] Varying alpha in {0.01, 0.5, 0.99} (default epsilon=0.1, gamma=0.95):")
    s_alpha = run_ql_experiment(
        "alpha",
        [
            ("Q-learning (alpha=0.01)", dict(epsilon=0.1, alpha=0.01, gamma=0.95)),
            ("Q-learning (alpha=0.5)", dict(epsilon=0.1, alpha=0.5, gamma=0.95)),
            ("Q-learning (alpha=0.99)", dict(epsilon=0.1, alpha=0.99, gamma=0.95)),
        ],
        make_ql_mdp(),
    )
    save_cum_reward_plot(
        s_alpha,
        "Problem 2(c): Cumulative Reward for $\\alpha \\in \\{0.01, 0.5, 0.99\\}$ vs. Random Agent",
        MEDIA_DIR / "p2_c_alpha.png",
    )

    # 2(d) Exploration schemes: uniform vs softmax (default alpha=0.2, epsilon=0.1, gamma=0.95)
    print("\n[2(d)] Exploration schemes: uniform vs softmax:")
    s_explore = run_ql_experiment(
        "explore",
        [
            ("Q-learning (uniform)", dict(epsilon=0.1, alpha=0.2, gamma=0.95, explore="uniform")),
            ("Q-learning (softmax)", dict(epsilon=0.1, alpha=0.2, gamma=0.95, explore="softmax")),
        ],
        make_ql_mdp(),
    )
    save_cum_reward_plot(
        s_explore,
        "Problem 2(d): Exploration Schemes (Uniform $\\varepsilon$-Greedy vs. Softmax)",
        MEDIA_DIR / "p2_d_explore.png",
    )

    # 2(e) Inspect annealing schedule values in QLearningAgent
    print("\n[2(e)] Annealing check (defaults vs anneal=True):")
    mdp_e_ql = make_ql_mdp()
    q_anneal = QLearningAgent(mdp_e_ql.get_actions(), epsilon=0.1, alpha=0.2, gamma=0.95, anneal=True)
    for ep in range(500):
        q_anneal.episode_number = ep
        for _ in range(200):
            q_anneal._anneal()
            q_anneal.step_number += 1
        if ep in (59, 499):
            print(f"  After {ep+1:3d} episodes x 200 steps: alpha={q_anneal.alpha:.5f}, "
                  f"epsilon={q_anneal.epsilon:.5f}")

    # 2(f) Blocked starting position: surround (1,1) with walls [(1,2), (2,1), (2,2)]
    print("\n[2(f)] Trapped Q-Learning agent with walls surrounding (1,1):")
    blocked_walls = [(1, 2), (2, 1), (2, 2)]
    mdp_blocked = make_ql_mdp(walls=blocked_walls)
    s_blocked = run_ql_experiment(
        "blocked",
        [
            ("Q-learning (trapped)", dict(epsilon=0.1, alpha=0.2, gamma=0.95)),
        ],
        mdp_blocked,
    )
    save_cum_reward_plot(
        s_blocked,
        "Problem 2(f): Cumulative Reward When Agent Is Blocked Around Start (1, 1)",
        MEDIA_DIR / "p2_f_blocked.png",
        dashed_indices=[1],
    )

    # Clean up temporary results directory
    if RESULTS_DIR.exists():
        shutil.rmtree(RESULTS_DIR)


if __name__ == "__main__":
    run_problem_1()
    run_problem_2()
    print("\nAll Assignment 5 experiments completed successfully!")
