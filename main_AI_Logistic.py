import os
import sys
import pygame
import neat
import matplotlib.pyplot as plt

from bird import Bird
from pipe import Pipe
from base import Base
from utils import draw_window

#varying initial conditions  after certain score - either velocity or logistic map A value
#human vs human

# ------------------- CHAOS PARAMETERS -------------------
CHAOS_X0 = 0.23457   # initial condition in (0,1)
CHAOS_R = 3.2         # logistic map parameter (chaotic range ~3.57-4)
CHAOS_MIN_H = 50
CHAOS_MAX_H = 600
# ------------------------------------------------------

pygame.init()
WIN_WIDTH = 500
WIN_HEIGHT = 800
WIN = pygame.display.set_mode((WIN_WIDTH, WIN_HEIGHT))
pygame.display.set_caption("Flappy Bird - NEAT (Chaotic Pipes)")

GEN = 0  # generation counter

def chaotic_next_height(x_prev):
    x = CHAOS_R * x_prev * (1.0 - x_prev)
    # numerical safety
    if x <= 0.0: x = 1e-9
    if x >= 1.0: x = 1.0 - 1e-9
    height = int(CHAOS_MIN_H + x * (CHAOS_MAX_H - CHAOS_MIN_H))
    return x, height

def eval_genomes(genomes, config):
    global WIN, GEN
    GEN += 1

    nets = []
    ge = []
    birds = []
    y_histories = []
    v_histories = []
    completed_histories = []  # histories of birds that have died (so we can still plot)

    for genome_id, genome in genomes:
        genome.fitness = 0.0
        net = neat.nn.FeedForwardNetwork.create(genome, config)
        nets.append(net)
        birds.append(Bird(230, 350))
        ge.append(genome)
        y_histories.append([])
        v_histories.append([])

    base = Base(730)

    # init chaotic generator
    chaos_x = CHAOS_X0
    chaos_x, h0 = chaotic_next_height(chaos_x)
    first_pipe = Pipe(600)
    first_pipe.height = h0
    first_pipe.top = first_pipe.height - first_pipe.PIPE_TOP.get_height()
    first_pipe.bottom = first_pipe.height + first_pipe.GAP
    pipes = [first_pipe]

    clock = pygame.time.Clock()
    score = 0
    last_passer_bird = None

    run = True
    while run and len(birds) > 0:
        clock.tick(30)
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()

        # choose relevant pipe for inputs
        pipe_ind = 0
        if len(pipes) > 1 and birds[0].x > pipes[0].x + pipes[0].PIPE_TOP.get_width():
            pipe_ind = 1

        # move birds and get NN decisions
        for i, bird in enumerate(list(birds)):  # iterate over copy to be safe
            bird.move()
            ge[i].fitness += 0.05
            # record histories
            y_histories[i].append(bird.y)
            v_histories[i].append(getattr(bird, "curr_vel", 0.0))

            inputs = (
                bird.y,
                abs(bird.y - pipes[pipe_ind].height),
                abs(bird.y - pipes[pipe_ind].bottom),
                pipes[pipe_ind].x - bird.x
            )
            output = nets[i].activate(inputs)
            if output[0] > 0.5:
                bird.jump()

        add_pipe = False
        rem = []
        # collect indices of birds to remove due to collision (we'll remove after)
        remove_indices = set()
        local_last_passer = None

        for pipe in pipes:
            pipe.move()
            # check collisions & passing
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

        # Remove birds that collided (remove indices in reverse order)
        for idx in sorted(remove_indices, reverse=True):
            # store their history
            completed_histories.append((y_histories[idx], v_histories[idx]))
            # pop from parallel lists
            birds.pop(idx)
            nets.pop(idx)
            ge.pop(idx)
            y_histories.pop(idx)
            v_histories.pop(idx)

        # If pipe passed, add next chaotic pipe
        if add_pipe:
            score += 1
            for gg in ge:
                gg.fitness += 5

            chaos_x, next_h = chaotic_next_height(chaos_x)
            new_pipe = Pipe(600)
            new_pipe.height = next_h
            new_pipe.top = new_pipe.height - new_pipe.PIPE_TOP.get_height()
            new_pipe.bottom = new_pipe.height + new_pipe.GAP
            pipes.append(new_pipe)

            # save last passer (if still alive)
            if local_last_passer is not None:
                if local_last_passer in birds:
                    last_passer_bird = local_last_passer
                else:
                    last_passer_bird = None

        # remove pipes that left screen
        for r in rem:
            if r in pipes:
                pipes.remove(r)

        # remove birds that hit ground or flew off top
        i = 0
        while i < len(birds):
            bird = birds[i]
            if bird.y + bird.img.get_height() >= 730 or bird.y < 0:
                # save history before removing
                completed_histories.append((y_histories[i], v_histories[i]))
                birds.pop(i)
                nets.pop(i)
                ge.pop(i)
                y_histories.pop(i)
                v_histories.pop(i)
            else:
                i += 1

        base.move()
        draw_window(WIN, birds, pipes, base, score, GEN)
        pygame.display.update()

        # ---------- STOP CONDITION: score > 10 ----------
        if score > 10:
            # choose a history to plot:
            target_y = None
            target_v = None

            # 1) prefer last passer if still alive and has history
            if last_passer_bird is not None and last_passer_bird in birds:
                idx = birds.index(last_passer_bird)
                if len(y_histories[idx]) > 0:
                    target_y = y_histories[idx]
                    target_v = v_histories[idx]

            # 2) else choose the longest completed history (any bird that died earlier)
            if target_y is None and len(completed_histories) > 0:
                target_y, target_v = max(completed_histories, key=lambda h: len(h[0]))

            # 3) else fallback to any currently-living bird with longest history
            if target_y is None and len(y_histories) > 0:
                idx = max(range(len(y_histories)), key=lambda ii: len(y_histories[ii]))
                target_y = y_histories[idx]
                target_v = v_histories[idx]

            # now plot/save if available
            if target_y is not None and target_v is not None and len(target_y) > 0:
                # first close pygame window so matplotlib can show properly
                pygame.quit()

                fname = f"phase_space_GEN{GEN}_score{score}_x0{CHAOS_X0:.6f}.png"
                plt.figure(figsize=(6,6))
                plt.plot(target_y, target_v, lw=1)
                plt.xlabel("y (position)")
                plt.ylabel("v (instantaneous displacement)")
                plt.title(f"Phase Space (GEN {GEN} | score {score} | x0={CHAOS_X0:.6f})")
                plt.grid(True)
                plt.tight_layout()
                plt.savefig(fname)
                print(f"[INFO] Phase space saved to: {os.path.abspath(fname)}")
                plt.show()   # this will block until you close the window
                plt.close()

            # stop the generation early
            run = False
            break

    # end eval_genomes
    return

# -------------------- NEAT runner code --------------------
def run(config_path):
    config = neat.Config(
        neat.DefaultGenome,
        neat.DefaultReproduction,
        neat.DefaultSpeciesSet,
        neat.DefaultStagnation,
        config_path
    )

    p = neat.Population(config)
    p.add_reporter(neat.StdOutReporter(True))
    stats = neat.StatisticsReporter()
    p.add_reporter(stats)

    winner = p.run(eval_genomes, 50)
    print("Finished NEAT run. Winner:", winner)

if __name__ == "__main__":
    local_dir = os.path.dirname(__file__)
    config_path = os.path.join(local_dir, "config-feedforward.txt")
    run(config_path)
