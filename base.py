import pygame
import os

# Load and scale the base image
BASE_IMG = pygame.transform.scale2x(
    pygame.image.load(os.path.join("assets", "base.png"))
)

class Base:
    VEL = 2  # scrolling speed
    WIDTH = BASE_IMG.get_width()
    IMG = BASE_IMG

    def __init__(self, y):
        self.y = y
        self.x1 = 0
        self.x2 = self.WIDTH

    def move(self):
        # move both base images to the left
        self.x1 -= self.VEL
        self.x2 -= self.VEL

        # loop them seamlessly
        if self.x1 + self.WIDTH < 0:
            self.x1 = self.x2 + self.WIDTH
        if self.x2 + self.WIDTH < 0:
            self.x2 = self.x1 + self.WIDTH

    def draw(self, win):
        win.blit(self.IMG, (self.x1, self.y))
        win.blit(self.IMG, (self.x2, self.y))
