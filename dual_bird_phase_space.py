import pygame, sys
from bird_phase_space import Bird
from pipe import Pipe
from base import Base
from utils import draw_window
import matplotlib.pyplot as plt

pygame.init()
WIN_WIDTH = 500
WIN_HEIGHT = 800
WIN = pygame.display.set_mode((WIN_WIDTH, WIN_HEIGHT))
pygame.display.set_caption("Flappy Bird - Two Player Phase Space")

def main():
    # Two birds: Yellow & Blue
    bird1 = Bird(200, 350)   # Player 1 (yellow, SPACE)
    bird2 = Bird(200, 350)   # Player 2 (blue, UP ARROW)

    # Replace second bird’s sprite with blue bird images
    bird2.RAW_IMGS = [
        pygame.image.load("assets/bluebird-downflap.png"),
        pygame.image.load("assets/bluebird-midflap.png"),
        pygame.image.load("assets/bluebird-upflap.png")
    ]
    bird2.IMGS = [pygame.transform.scale_by(img, 1.8) for img in bird2.RAW_IMGS]

    base = Base(730)
    pipes = [Pipe(600)]
    clock = pygame.time.Clock()
    score = 0

    # Phase space data for both players
    y1_vals, v1_vals = [], []
    y2_vals, v2_vals = [], []

    run = True
    while run:
        clock.tick(30)
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                run = False
                pygame.quit()
                sys.exit()
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_SPACE:   # Bird 1 jump
                    bird1.jump()
                if event.key == pygame.K_UP:      # Bird 2 jump
                    bird2.jump()

        bird1.move()
        bird2.move()

        # Log phase space
        y1_vals.append(bird1.y)
        v1_vals.append(bird1.curr_vel)

        y2_vals.append(bird2.y)
        v2_vals.append(bird2.curr_vel)

        add_pipe = False
        rem = []
        for pipe in pipes:
            # If either collides → game over
            if pipe.collide(bird1) or pipe.collide(bird2):
                run = False

            if pipe.x + pipe.PIPE_TOP.get_width() < 0:
                rem.append(pipe)

            if not pipe.passed and pipe.x < min(bird1.x, bird2.x):
                pipe.passed = True
                add_pipe = True

            pipe.move()

        if add_pipe:
            score += 1
            pipes.append(Pipe(600))

        for r in rem:
            pipes.remove(r)

        if bird1.y + bird1.img.get_height() >= 730 or bird2.y + bird2.img.get_height() >= 730:
            run = False

        base.move()
        draw_window(WIN, [bird1, bird2], pipes, base, score, gen=1)

    # --- After game ends: Plot both phase spaces ---
    plt.figure(figsize=(6, 6))
    plt.plot(y1_vals, v1_vals, color="gold", lw=1.5, label="Yellow Bird (SPACE)", alpha=0.5)
    plt.plot(y2_vals, v2_vals, color="blue", lw=1.5, label="Blue Bird (UP)", alpha=0.5)
    plt.xlabel("y (position)")
    plt.ylabel("v (velocity)")
    plt.title("Two-Player Flappy Bird Phase Space")
    plt.legend()
    plt.grid(True)
    plt.show()

if __name__ == "__main__":
    main()
