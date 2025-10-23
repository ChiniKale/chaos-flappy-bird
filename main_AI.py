import pygame, neat, time, os, random, sys
from bird import Bird
from pipe import Pipe
from base import Base
from utils import draw_window

pygame.init()
WIN_WIDTH = 500
WIN_HEIGHT = 800
WIN = pygame.display.set_mode((WIN_WIDTH, WIN_HEIGHT))
pygame.display.set_caption("Flappy Bird")

GEN = 0  # Track generations

def eval_genomes(genomes, config):
    global WIN, GEN
    GEN += 1

    nets = []
    ge = []
    birds = []

    for genome_id, genome in genomes:
        genome.fitness = 0  # start fitness
        net = neat.nn.FeedForwardNetwork.create(genome, config)
        nets.append(net)
        birds.append(Bird(230, 350))
        ge.append(genome)

    base = Base(730)
    pipes = [Pipe(600)]
    clock = pygame.time.Clock()
    score = 0

    run = True
    while run and len(birds) > 0:
        clock.tick(30)
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()

        pipe_ind = 0
        if len(birds) > 0:
            if len(pipes) > 1 and birds[0].x > pipes[0].x + pipes[0].PIPE_TOP.get_width():
                pipe_ind = 1  # choose next pipe if first is passed

        for x, bird in enumerate(birds):
            bird.move()
            ge[x].fitness += 0.1  # small reward for staying alive

            # NN inputs: bird.y, distance to pipe, top/bottom pipe positions
            output = nets[x].activate((
                bird.y,
                abs(bird.y - pipes[pipe_ind].height),
                abs(bird.y - pipes[pipe_ind].bottom),
                pipes[pipe_ind].x - bird.x
            ))

            if output[0] > 0.5:  # jump if NN says so
                bird.jump()

        add_pipe = False
        rem = []
        for pipe in pipes:
            pipe.move()
            for x, bird in enumerate(birds):
                if pipe.collide(bird):
                    ge[x].fitness -= 1
                    birds.pop(x)
                    nets.pop(x)
                    ge.pop(x)

                if not pipe.passed and pipe.x < bird.x:
                    pipe.passed = True
                    add_pipe = True

            if pipe.x + pipe.PIPE_TOP.get_width() < 0:
                rem.append(pipe)

        if add_pipe:
            score += 1
            for g in ge:
                g.fitness += 5  # reward for passing pipe
            pipes.append(Pipe(600))

        for r in rem:
            pipes.remove(r)

        for x, bird in enumerate(birds):
            if bird.y + bird.img.get_height() >= 730 or bird.y < 0:
                birds.pop(x)
                nets.pop(x)
                ge.pop(x)

        base.move()
        draw_window(WIN, birds, pipes, base, score, GEN)
        best_genome = max(genomes, key=lambda g: g[1].fitness)[1]
        draw_net(WIN, best_genome, config, x=WIN.get_width() - 250, y=20, node_radius=8)
        pygame.display.update()


import pygame
import neat

def draw_net(
    screen, genome, config, 
    x=50, y=50, layer_gap=120, node_gap=40, node_radius=10
):
    """
    Draws a feedforward neural network using pygame.
    screen: pygame.Surface
    genome: neat.DefaultGenome
    config: neat.Config
    """

    net = neat.nn.FeedForwardNetwork.create(genome, config)

    # Separate nodes
    input_nodes = list(config.genome_config.input_keys)
    output_nodes = list(config.genome_config.output_keys)
    hidden_nodes = [n for n in genome.nodes.keys() if n not in input_nodes + output_nodes]

    # Layout (inputs → hidden → outputs)
    layers = [input_nodes, hidden_nodes, output_nodes]
    positions = {}
    for i, layer in enumerate(layers):
        for j, node in enumerate(layer):
            positions[node] = (
                x + i * layer_gap,
                y + j * node_gap
            )

    # --- Draw connections ---
    for cg in genome.connections.values():
        if cg.enabled:
            n1, n2 = cg.key
            start = positions[n1]
            end = positions[n2]

            # green for positive, red for negative
            color = (0, 200, 0) if cg.weight > 0 else (200, 0, 0)
            width = max(1, int(abs(cg.weight) * 2))

            pygame.draw.line(screen, color, start, end, width)

    # --- Draw nodes ---
    font = pygame.font.SysFont("Arial", 12)
    for node, (nx, ny) in positions.items():
        # pick color by type
        if node in input_nodes:
            color = (70, 130, 180)   # steel blue
        elif node in output_nodes:
            color = (34, 139, 34)    # forest green
        else:
            color = (100, 100, 100)  # gray

        pygame.draw.circle(screen, color, (nx, ny), node_radius)
        pygame.draw.circle(screen, (255, 255, 255), (nx, ny), node_radius, 1)

        # draw node label
        label = str(node)
        text = font.render(label, True, (255, 255, 255))
        screen.blit(text, (nx - text.get_width() // 2, ny - text.get_height() // 2))

def run(config_path):
    config = neat.Config(neat.DefaultGenome, neat.DefaultReproduction,
                         neat.DefaultSpeciesSet, neat.DefaultStagnation,
                         config_path)

    p = neat.Population(config)

    p.add_reporter(neat.StdOutReporter(True))
    stats = neat.StatisticsReporter()
    p.add_reporter(stats)

    winner = p.run(eval_genomes, 50)  # run for 50 generations

if __name__ == "__main__":
    local_dir = os.path.dirname(__file__)
    config_path = os.path.join(local_dir, "config-feedforward.txt")
    run(config_path)
