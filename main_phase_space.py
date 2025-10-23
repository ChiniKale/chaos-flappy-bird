import pygame, sys
from bird_phase_space import Bird
from pipe_logistic import Pipe
from base import Base
from utils import draw_window
import matplotlib.pyplot as plt

pygame.init()
WIN_WIDTH = 500
WIN_HEIGHT = 800
WIN = pygame.display.set_mode((WIN_WIDTH, WIN_HEIGHT))
pygame.display.set_caption("Flappy Bird")

def main():
    bird = Bird(230, 350)
    base = Base(730)
    pipes = [Pipe(600)]
    clock = pygame.time.Clock()
    score = 0

    # --- Data for phase space ---
    y_vals = []
    v_vals = []

    run = True
    while run:
        clock.tick(30)
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                run = False
                pygame.quit()      
                sys.exit()
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_SPACE:
                    bird.jump() 

        bird.move()

        # log phase space data
        if 20<=score<=30:
            y_vals.append(bird.y)
            v_vals.append(bird.curr_vel)

        add_pipe = False
        rem = []
        for pipe in pipes:
            if pipe.collide(bird):
                run = False

            if pipe.x + pipe.PIPE_TOP.get_width() < 0:
                rem.append(pipe)

            if not pipe.passed and pipe.x < bird.x:
                pipe.passed = True
                add_pipe = True

            pipe.move()

        if add_pipe:
            score += 1
            pipes.append(Pipe(600))

        for r in rem:
            pipes.remove(r)

        if bird.y + bird.img.get_height() >= 730:
            run = False

        base.move()
        draw_window(WIN, [bird], pipes, base, score, gen=1)

    # --- After game ends: Plot phase space ---
    plt.figure(figsize=(6, 6))
    plt.plot(y_vals, v_vals, lw=1)
    plt.xlabel("y (position)")
    plt.ylabel("v (velocity)")
    plt.title("Flappy Bird Phase Space (y vs v)")
    plt.grid(True)
    plt.show()

if __name__ == "__main__":
    main()
