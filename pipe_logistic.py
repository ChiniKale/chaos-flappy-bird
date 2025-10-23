import pygame
import os

PIPE_IMG = pygame.transform.scale2x(
    pygame.image.load(os.path.join("assets", "pipe-green.png"))
)

class Pipe:
    GAP = 200
    VEL = 6.5

    # --- Logistic map variables (class-level so all pipes share sequence) ---
    logistic_r = 3.2  # chaos regime
    logistic_x = 0.701250  # initial seed between 0 and 1

    def __init__(self, x):
        self.x = x
        self.height = 0
        self.top = 0
        self.bottom = 0
        self.PIPE_TOP = pygame.transform.flip(PIPE_IMG, False, True)
        self.PIPE_BOTTOM = PIPE_IMG
        self.passed = False
        self.set_height()

    @classmethod
    def logistic_next(cls):
        """Generate next chaotic value using logistic map"""
        cls.logistic_x = cls.logistic_r * cls.logistic_x * (1 - cls.logistic_x)
        return cls.logistic_x

    def set_height(self):
        # constrain pipe gap within visible screen
        min_height = 50
        max_height = 500

        # use logistic map instead of random
        x_val = Pipe.logistic_next()  # value between 0 and 1
        self.height = int(min_height + x_val * (max_height - min_height))

        self.top = self.height - self.PIPE_TOP.get_height()
        self.bottom = self.height + self.GAP

    def move(self):
        self.x -= self.VEL

    def draw(self, win):
        win.blit(self.PIPE_TOP, (self.x, self.top))
        win.blit(self.PIPE_BOTTOM, (self.x, self.bottom))

    def collide(self, bird):
        bird_mask = bird.get_mask()
        top_mask = pygame.mask.from_surface(self.PIPE_TOP)
        bottom_mask = pygame.mask.from_surface(self.PIPE_BOTTOM)

        top_offset = (self.x - bird.x, self.top - round(bird.y))
        bottom_offset = (self.x - bird.x, self.bottom - round(bird.y))

        b_point = bird_mask.overlap(bottom_mask, bottom_offset)
        t_point = bird_mask.overlap(top_mask, top_offset)

        if t_point or b_point:
            return True
        return False
