
#!/usr/bin/env python3
"""
batch_run.py

Sweep x0 from 0.1 to 0.9 (9 points), chaos_r = 3.2.
For each x0: run NEAT generation-by-generation until any bird reaches score = 30.
When that happens: save the phase-space plot (score 20–30 window) for the responsible bird and stop the run for that x0.
"""

import os
import sys
import time
import pygame
import neat
import numpy as np
import matplotlib.pyplot as plt

# import your game modules
from bird import Bird
from pipe import Pipe
from base import Base
from utils import draw_window

X0_VALUES = np.linspace(0.4, 0.41, 9)   # 9 increments from 0.1 to 0.9 inclusive
CHAOS_R = 1.7
CHAOS_MIN_H = 50
CHAOS_MAX_H = 600

# ----------------- CONFIG -----------------
CONFIG_PATH = os.path.join(os.path.dirname(__file__), "config-feedforward.txt")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), f"results_{10*CHAOS_R}")
os.makedirs(RESULTS_DIR, exist_ok=True)

MAX_GENERATIONS_PER_X0 = 50
POP_REPORT_PROGRESS = True
# ------------------------------------------

pygame.init()
WIN_WIDTH = 500
WIN_HEIGHT = 800

def chaotic_next_height(x_prev, r=CHAOS_R):
    """Return (x_next, mapped_height)."""
    x = r * x_prev * (1.0 - x_prev)
    if x <= 0.0: x = 1e-9
    if x >= 1.0: x = 1.0 - 1e-9
    height = int(CHAOS_MIN_H + x * (CHAOS_MAX_H - CHAOS_MIN_H))
    return x, height

FOUND_FOR_CURRENT_X0 = False
SAVED_FILENAME = None

def eval_genomes_factory(x0_initial):
    def eval_genomes(genomes, config):
        global FOUND_FOR_CURRENT_X0, SAVED_FILENAME

        pygame.init()
        pygame.font.init()

        screen = pygame.display.set_mode((WIN_WIDTH, WIN_HEIGHT))
        pygame.display.set_caption(f"Flappy Bird - NEAT (x0={x0_initial:.6f})")

        nets, ge, birds = [], [], []
        y_histories, v_histories = [], []
        y_histories_20_30, v_histories_20_30 = [], []

        for _, genome in genomes:
            genome.fitness = 0.0
            nets.append(neat.nn.FeedForwardNetwork.create(genome, config))
            birds.append(Bird(230, 350))
            ge.append(genome)
            y_histories.append([])
            v_histories.append([])
            y_histories_20_30.append([])
            v_histories_20_30.append([])

        base = Base(730)

        chaos_x = x0_initial
        chaos_x, h0 = chaotic_next_height(chaos_x, CHAOS_R)
        p0 = Pipe(600)
        p0.height = h0
        p0.top = p0.height - p0.PIPE_TOP.get_height()
        p0.bottom = p0.height + p0.GAP
        pipes = [p0]

        clock = pygame.time.Clock()
        score = 0
        last_passer_bird = None
        run = True

        try:
            while run and len(birds) > 0:
                clock.tick(30)

                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        pygame.quit()
                        sys.exit()

                pipe_ind = 0
                if len(pipes) > 1 and birds[0].x > pipes[0].x + pipes[0].PIPE_TOP.get_width():
                    pipe_ind = 1

                for i, bird in enumerate(list(birds)):
                    bird.move()
                    ge[i].fitness += 0.05

                    # full trajectory (optional)
                    y_histories[i].append(bird.y)
                    v_histories[i].append(getattr(bird, "curr_vel", 0.0))

                    # record only between score 20–30 ##DO THIS
                    if 1 <= score <= 60:
                        y_histories_20_30[i].append(bird.y)
                        v_histories_20_30[i].append(getattr(bird, "curr_vel", 0.0))

                    inputs = (
                        bird.y,
                        abs(bird.y - pipes[pipe_ind].height),
                        abs(bird.y - pipes[pipe_ind].bottom),
                        pipes[pipe_ind].x - bird.x
                    )
                    out = nets[i].activate(inputs)
                    if out[0] > 0.5:
                        bird.jump()

                add_pipe = False
                rem = []
                remove_indices = set()
                local_last_passer = None

                for pipe in pipes:
                    pipe.move()
                    for i, bird in enumerate(birds):
                        if pipe.collide(bird):
                            ge[i].fitness -= 1
                            remove_indices.add(i)
                        if not pipe.passed and pipe.x < bird.x:
                            pipe.passed = True
                            add_pipe = True
                            local_last_passer = bird
                    if pipe.x + pipe.PIPE_TOP.get_width() < 0:
                        rem.append(pipe)

                for idx in sorted(remove_indices, reverse=True):
                    birds.pop(idx)
                    nets.pop(idx)
                    ge.pop(idx)
                    y_histories.pop(idx)
                    v_histories.pop(idx)
                    y_histories_20_30.pop(idx)
                    v_histories_20_30.pop(idx)

                if add_pipe:
                    score += 1
                    for gg in ge:
                        gg.fitness += 5
                    chaos_x, next_h = chaotic_next_height(chaos_x, CHAOS_R)
                    new_pipe = Pipe(600)
                    new_pipe.height = next_h
                    new_pipe.top = new_pipe.height - new_pipe.PIPE_TOP.get_height()
                    new_pipe.bottom = new_pipe.height + new_pipe.GAP
                    pipes.append(new_pipe)

                    if local_last_passer is not None and local_last_passer in birds:
                        last_passer_bird = local_last_passer

                for r in rem:
                    if r in pipes:
                        pipes.remove(r)

                i = 0
                while i < len(birds):
                    bird = birds[i]
                    if bird.y + bird.img.get_height() >= 730 or bird.y < 0:
                        birds.pop(i)
                        nets.pop(i)
                        ge.pop(i)
                        y_histories.pop(i)
                        v_histories.pop(i)
                        y_histories_20_30.pop(i)
                        v_histories_20_30.pop(i)
                    else:
                        i += 1

                base.move()
                draw_window(screen, birds, pipes, base, score, gen=0)
                pygame.display.update()

                # ---------- STOP CONDITION: score == 30 ----------
                if score >= 60:
                    target_y, target_v = None, None

                    if last_passer_bird is not None and last_passer_bird in birds:
                        idx = birds.index(last_passer_bird)
                        target_y = y_histories_20_30[idx]
                        target_v = v_histories_20_30[idx]

                    if (target_y is None or len(target_y) == 0) and any(len(h) > 0 for h in y_histories_20_30):
                        idx = max(range(len(y_histories_20_30)), key=lambda ii: len(y_histories_20_30[ii]))
                        target_y = y_histories_20_30[idx]
                        target_v = v_histories_20_30[idx]

                    if target_y is not None and len(target_y) > 0:
                        pygame.quit()
                        fname = os.path.join(RESULTS_DIR, f"phase_space_x0_{x0_initial:.6f}_r{CHAOS_R:.3f}.png")
                        plt.figure(figsize=(6,6))
                        plt.plot(target_y, target_v, lw=1)
                        plt.xlabel("y (position)")
                        plt.ylabel("v (instantaneous displacement)")
                        plt.title(f"Phase Space (score 0–60) x0={x0_initial:.6f} r={CHAOS_R:.3f}")
                        plt.grid(True)
                        plt.tight_layout()
                        plt.savefig(fname)
                        plt.close()
                        print(f"[INFO] Saved phase-space (20–30): {os.path.abspath(fname)}")
                        FOUND_FOR_CURRENT_X0 = True
                        SAVED_FILENAME = fname
                    else:
                        print("[WARN] Reached score 30 but no phase-space data between 20–30.")

                    run = False
                    break
        finally:
            try:
                pygame.display.quit()
            except Exception:
                pass

        return

    return eval_genomes

def run_batch(config_path=CONFIG_PATH):
    global FOUND_FOR_CURRENT_X0, SAVED_FILENAME
    config = neat.Config(
        neat.DefaultGenome,
        neat.DefaultReproduction,
        neat.DefaultSpeciesSet,
        neat.DefaultStagnation,
        config_path
    )

    for x0 in X0_VALUES:
        print("\n" + "="*60)
        print(f"[RUN] Starting sweep for x0 = {x0:.6f}   (chaos_r = {CHAOS_R})")
        FOUND_FOR_CURRENT_X0 = False
        SAVED_FILENAME = None

        p = neat.Population(config)
        if POP_REPORT_PROGRESS:
            p.add_reporter(neat.StdOutReporter(True))
        stats = neat.StatisticsReporter()
        p.add_reporter(stats)

        bound_eval = eval_genomes_factory(x0)

        for gen in range(1, MAX_GENERATIONS_PER_X0 + 1):
            print(f"[NEAT] Running generation {gen} for x0={x0:.6f} ...")
            p.run(bound_eval, 1)
            if FOUND_FOR_CURRENT_X0:
                print(f"[RUN] Found solution for x0={x0:.6f}. Saved: {SAVED_FILENAME}")
                break
        else:
            print(f"[RUN] Reached max generations ({MAX_GENERATIONS_PER_X0}) for x0={x0:.6f} without achieving score=30")

        time.sleep(0.5)

    print("\n[ALL DONE] Sweep complete. Results in:", os.path.abspath(RESULTS_DIR))

if __name__ == "__main__":
    run_batch()

