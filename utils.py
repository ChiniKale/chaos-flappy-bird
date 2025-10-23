import pygame
import os

BG_IMG = pygame.transform.scale(
    pygame.image.load(os.path.join("assets", "background-day.png")), 
    (500, 800)
)

def draw_window(win, birds, pipes, base, score, gen):
    # draw the background scaled to fit full window
    win.blit(BG_IMG, (0, 0))

    for pipe in pipes:
        pipe.draw(win)

    base.draw(win)
    
    for bird in birds:
        bird.draw(win)
    
    font = pygame.font.SysFont("comicsans", 50)
    text = font.render("Score: " + str(score), True, (255, 255, 255))
    win.blit(text, (10, 10))

    text = font.render("Gen: " + str(gen), 1, (255,255,255))
    win.blit(text, (10, 70))

    pygame.display.update()
