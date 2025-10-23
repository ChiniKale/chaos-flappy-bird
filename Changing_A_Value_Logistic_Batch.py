#!/usr/bin/env python3
"""
batch_run.py

Sweep x0 from X0_VALUES. For each x0:
 - Use logistic map (r = CHAOS_R) to generate pipe heights.
 - score 0..20: logistic seed = x0 (A1)
 - score 20..40: logistic seed = A2
 - record phase-space (y vs v) for frames while score is 0..40
 - stop when score >= 40 and save combined phase-space plot for:
       10–20 (blue) and 30–40 (red)
"""

import os
import sys
import time
import pygame
import neat
import numpy as np
import matplotlib.pyplot as plt

from bird import Bird
from pipe import Pipe
from base import Base
from utils import draw_window

# Sweep values (unchanged)
X0_VALUES = np.linspace(0.7, 0.71, 9)

# Chaos / logistic-map parameters
CHAOS_R = 3.2
CHAOS_MIN_H = 50
CHAOS_MAX_H = 500
DEFAULT_A2 = 2  # second logistic initial condition

CONFIG_PATH = os.path.join(os.path.dirname(__file__), "config-feedforward.txt")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), f"results_{10*CHAOS_R}")
os.makedirs(RESULTS_DIR, exist_ok=True)

MAX_GENERATIONS_PER_X0 = 50
POP_REPORT_PROGRESS = True

pygame.init()
WIN_WIDTH = 500
WIN_HEIGHT = 800

def chaotic_next_height(x_prev, r=CHAOS_R):
    x = r * x_prev * (1.0 - x_prev)
    x = max(min(x, 1-1e-9), 1e-9)
    height = int(CHAOS_MIN_H + x * (CHAOS_MAX_H - CHAOS_MIN_H))
    return x, height

def eval_genomes_factory(x0_initial):
    def eval_genomes(genomes, config):
        pygame.init()
        pygame.font.init()
        screen = pygame.display.set_mode((WIN_WIDTH, WIN_HEIGHT))
        pygame.display.set_caption(f"Flappy Bird - NEAT (x0={x0_initial:.6f})")

        nets, ge, birds = [], [], []
        y_hist_10_20, v_hist_10_20 = [], []
        y_hist_30_40, v_hist_30_40 = [], []

        for _, genome in genomes:
            genome.fitness = 0.0
            nets.append(neat.nn.FeedForwardNetwork.create(genome, config))
            birds.append(Bird(230, 350))
            ge.append(genome)
            y_hist_10_20.append([])
            v_hist_10_20.append([])
            y_hist_30_40.append([])
            v_hist_30_40.append([])

        base = Base(730)

        # Start with A1
        chaos_x = x0_initial
        chaos_x, h0 = chaotic_next_height(chaos_x, CHAOS_R)
        p0 = Pipe(600)
        p0.height = h0
        p0.top = p0.height - p0.PIPE_TOP.get_height()
        p0.bottom = p0.height + p0.GAP
        pipes = [p0]

        clock = pygame.time.Clock()
        score = 0
        run = True
        last_passer_bird = None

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

                # record only score 10–20
                if 10 <= score <= 20:
                    y_hist_10_20[i].append(bird.y)
                    v_hist_10_20[i].append(getattr(bird, "curr_vel", 0.0))
                # record only score 30–40
                if 30 <= score <= 40:
                    y_hist_30_40[i].append(bird.y)
                    v_hist_30_40[i].append(getattr(bird, "curr_vel", 0.0))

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
                y_hist_10_20.pop(idx)
                v_hist_10_20.pop(idx)
                y_hist_30_40.pop(idx)
                v_hist_30_40.pop(idx)

            if add_pipe:
                score += 1
                for gg in ge:
                    gg.fitness += 5

                if score == 20:
                    chaos_x = DEFAULT_A2  # switch logistic seed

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
                    y_hist_10_20.pop(i)
                    v_hist_10_20.pop(i)
                    y_hist_30_40.pop(i)
                    v_hist_30_40.pop(i)
                else:
                    i += 1

            base.move()
            draw_window(screen, birds, pipes, base, score, gen=0)
            pygame.display.update()

            if score >= 40:
                # pick bird with longest history
                idx = 0
                lengths = [len(h) for h in y_hist_10_20]
                if lengths:
                    idx = lengths.index(max(lengths))
                plt.figure(figsize=(6,6))
                if len(y_hist_10_20[idx]) > 0:
                    plt.plot(y_hist_10_20[idx], v_hist_10_20[idx], lw=1, color="tab:blue", label="score 10–20")
                if len(y_hist_30_40[idx]) > 0:
                    plt.plot(y_hist_30_40[idx], v_hist_30_40[idx], lw=1, color="tab:red", label="score 30–40")
                plt.xlabel("y (position)")
                plt.ylabel("v (instantaneous displacement)")
                plt.title(f"Phase Space (score 10–20 & 30–40) x0={x0_initial:.6f} r={CHAOS_R:.3f}")
                plt.grid(True)
                plt.legend()
                fname = os.path.join(RESULTS_DIR, f"phase_space_x0_{x0_initial:.6f}_r{CHAOS_R:.3f}.png")
                plt.tight_layout()
                plt.savefig(fname)
                plt.close()
                print(f"[INFO] Saved combined phase-space: {os.path.abspath(fname)}")
                pygame.quit()
                break
    return eval_genomes

def run_batch(config_path=CONFIG_PATH):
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
        p = neat.Population(config)
        if POP_REPORT_PROGRESS:
            p.add_reporter(neat.StdOutReporter(True))
        stats = neat.StatisticsReporter()
        p.add_reporter(stats)

        bound_eval = eval_genomes_factory(x0)

        for gen in range(1, MAX_GENERATIONS_PER_X0 + 1):
            print(f"[NEAT] Running generation {gen} for x0={x0:.6f} ...")
            p.run(bound_eval, 1)
            break  # stop once we finish one run per x0

        time.sleep(0.5)

    print("\n[ALL DONE] Sweep complete. Results in:", os.path.abspath(RESULTS_DIR))

if __name__ == "__main__":
    run_batch()
