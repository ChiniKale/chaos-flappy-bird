#!/usr/bin/env python3
"""
batch_run.py

Sweep x0 from 0.1 to 0.9 (9 points), mu = 3.2.
For each x0: run NEAT generation-by-generation until any bird reaches score > 10.
When that happens: save the phase-space plot for the responsible bird and stop the run for that x0.
"""

import os
import sys
import time
import math
import pygame
import neat
import numpy as np
import matplotlib.pyplot as plt

# import your game modules (adjust if names/paths differ)
from bird import Bird
from pipe import Pipe
from base import Base
from utils import draw_window


X0_VALUES = np.linspace(0.4, 0.8, 2)   # increments 
mu = 2                           # chaos
CHAOS_MIN_H = 50
CHAOS_MAX_H = 500

# ----------------- CONFIG -----------------
CONFIG_PATH = os.path.join(os.path.dirname(__file__), "config-feedforward.txt")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), f"tent_map_results_{10*mu}")
os.makedirs(RESULTS_DIR, exist_ok=True)

MAX_GENERATIONS_PER_X0 = 50             # safety cap per x0
POP_REPORT_PROGRESS = True              # print NEAT stdout reporter? True/False
# ------------------------------------------

pygame.init()
WIN_WIDTH = 500
WIN_HEIGHT = 800
# we will create/destroy display inside eval_genomes to ensure matplotlib plays nicely

def chaotic_next_height(x_prev, r=mu):
    """Return (x_next, mapped_height). x in (0,1) -> height in [CHAOS_MIN_H, CHAOS_MAX_H]."""
    if(x_prev < 0.5):
        x = r * x_prev
    else:
        x = r * (1.0 - x_prev)
    # numerical safety
    if x <= 0.0: x = 1e-9
    if x >= 1.0: x = 1.0 - 1e-9
    height = int(CHAOS_MIN_H + x * (CHAOS_MAX_H - CHAOS_MIN_H))
    return x, height

# A global flag set by eval_genomes to inform caller that it saved a plot for the current x0
FOUND_FOR_CURRENT_X0 = False
SAVED_FILENAME = None

def eval_genomes_factory(x0_initial):
    """
    Returns an eval_genomes(genomes, config) closure bound to a specific chaotic initial condition x0_initial.
    This version ensures pygame (and pygame.font) are initialized each time and
    correctly updates FOUND_FOR_CURRENT_X0 / SAVED_FILENAME.
    """
    def eval_genomes(genomes, config):
        global FOUND_FOR_CURRENT_X0, SAVED_FILENAME

        # Ensure pygame subsystems are initialized for this eval (fixes "font not initialized")
        pygame.init()
        try:
            pygame.font.init()
        except Exception:
            pass

        # create pygame window local to this eval so we can quit (prevents matplotlib issues)
        screen = pygame.display.set_mode((WIN_WIDTH, WIN_HEIGHT))
        pygame.display.set_caption(f"Flappy Bird - NEAT (x0={x0_initial:.6f})")

        # Prepare NEAT agents
        nets = []
        ge = []
        birds = []
        y_histories = []
        v_histories = []
        completed_histories = []

        for genome_id, genome in genomes:
            genome.fitness = 0.0
            nets.append(neat.nn.FeedForwardNetwork.create(genome, config))
            birds.append(Bird(230, 350))
            ge.append(genome)
            y_histories.append([])
            v_histories.append([])

        base = Base(730)

        # Init chaotic sequence starting from x0_initial
        chaos_x = x0_initial
        # create first pipe deterministically
        chaos_x, h0 = chaotic_next_height(chaos_x, mu)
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

                # handle pygame events (lets window remain responsive)
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        pygame.quit()
                        sys.exit()

                # choose the pipe index for inputs (closest upcoming)
                pipe_ind = 0
                if len(pipes) > 1 and birds[0].x > pipes[0].x + pipes[0].PIPE_TOP.get_width():
                    pipe_ind = 1

                # Move birds, record phase data, feed NN
                for i, bird in enumerate(list(birds)):  # iterate over copy for safety
                    bird.move()
                    ge[i].fitness += 0.05
                    y_histories[i].append(bird.y)
                    v_histories[i].append(getattr(bird, "curr_vel", 0.0))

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

                # remove collided birds
                for idx in sorted(remove_indices, reverse=True):
                    completed_histories.append((y_histories[idx], v_histories[idx]))
                    birds.pop(idx)
                    nets.pop(idx)
                    ge.pop(idx)
                    y_histories.pop(idx)
                    v_histories.pop(idx)

                # if pipe passed: create next chaotic pipe deterministically
                if add_pipe:
                    score += 1
                    for gg in ge:
                        gg.fitness += 5
                    chaos_x, next_h = chaotic_next_height(chaos_x, mu)
                    new_pipe = Pipe(600)
                    new_pipe.height = next_h
                    new_pipe.top = new_pipe.height - new_pipe.PIPE_TOP.get_height()
                    new_pipe.bottom = new_pipe.height + new_pipe.GAP
                    pipes.append(new_pipe)

                    # record last passer (if alive)
                    if local_last_passer is not None:
                        if local_last_passer in birds:
                            last_passer_bird = local_last_passer
                        else:
                            last_passer_bird = None

                # remove pipes and out-of-bounds birds (save their histories)
                for r in rem:
                    if r in pipes:
                        pipes.remove(r)

                i = 0
                while i < len(birds):
                    bird = birds[i]
                    if bird.y + bird.img.get_height() >= 730 or bird.y < 0:
                        completed_histories.append((y_histories[i], v_histories[i]))
                        birds.pop(i)
                        nets.pop(i)
                        ge.pop(i)
                        y_histories.pop(i)
                        v_histories.pop(i)
                    else:
                        i += 1

                base.move()
                draw_window(screen, birds, pipes, base, score, gen=0)
                pygame.display.update()

                # ---------- STOP CONDITION: score > 10 ----------
                if score > 10:
                    # pick history to save: prefer last passer, else best completed, else longest alive
                    target_y = None
                    target_v = None

                    if last_passer_bird is not None and last_passer_bird in birds:
                        idx = birds.index(last_passer_bird)
                        if len(y_histories[idx]) > 0:
                            target_y = y_histories[idx]
                            target_v = v_histories[idx]

                    if target_y is None and len(completed_histories) > 0:
                        target_y, target_v = max(completed_histories, key=lambda h: len(h[0]))

                    if target_y is None and len(y_histories) > 0:
                        idx = max(range(len(y_histories)), key=lambda ii: len(y_histories[ii]))
                        target_y = y_histories[idx]
                        target_v = v_histories[idx]

                    if target_y is not None and target_v is not None and len(target_y) > 0:
                        # save and show plot (first quit pygame)
                        pygame.quit()
                        fname = os.path.join(RESULTS_DIR, f"phase_space_x0_{x0_initial:.6f}_r{mu:.3f}.png")
                        plt.figure(figsize=(6,6))
                        plt.plot(target_y, target_v, lw=1)
                        plt.xlabel("y (position)")
                        plt.ylabel("v (instantaneous displacement)")
                        plt.title(f"Phase Space x0={x0_initial:.6f} r={mu:.3f} score={score}")
                        plt.grid(True)
                        plt.tight_layout()
                        plt.savefig(fname)
                        plt.close()
                        print(f"[INFO] Saved phase-space: {os.path.abspath(fname)}")
                        FOUND_FOR_CURRENT_X0 = True
                        SAVED_FILENAME = fname
                    else:
                        print("[WARN] Score > 10 but no history available to save.")

                    # stop this eval early
                    run = False
                    break
        finally:
            # ensure display is quit so next eval can recreate it cleanly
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
        print(f"[RUN] Starting sweep for x0 = {x0:.6f}   (mu = {mu})")
        FOUND_FOR_CURRENT_X0 = False
        SAVED_FILENAME = None

        # create fresh population for each x0
        p = neat.Population(config)

        if POP_REPORT_PROGRESS:
            p.add_reporter(neat.StdOutReporter(True))
        stats = neat.StatisticsReporter()
        p.add_reporter(stats)

        # attach our bound eval function
        bound_eval = eval_genomes_factory(x0)

        # run generation-by-generation so we can stop early when the plot is saved
        for gen in range(1, MAX_GENERATIONS_PER_X0 + 1):
            print(f"[NEAT] Running generation {gen} for x0={x0:.6f} ...")
            p.run(bound_eval, 1)  # evaluate 1 generation (calls bound_eval)
            if FOUND_FOR_CURRENT_X0:
                print(f"[RUN] Found solution for x0={x0:.6f}. Saved: {SAVED_FILENAME}")
                break
        else:
            print(f"[RUN] Reached max generations ({MAX_GENERATIONS_PER_X0}) for x0={x0:.6f} without achieving score>10")

        # small pause between runs (optional)
        time.sleep(0.5)

    print("\n[ALL DONE] Sweep complete. Results in:", os.path.abspath(RESULTS_DIR))


if __name__ == "__main__":
    run_batch()
