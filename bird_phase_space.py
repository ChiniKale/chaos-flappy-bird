import pygame

BIRD_SCALE = 1.8  # adjust to taste

class Bird:
    # load & scale images once at class level
    RAW_IMGS = [
        pygame.image.load("assets/yellowbird-downflap.png"),
        pygame.image.load("assets/yellowbird-midflap.png"),
        pygame.image.load("assets/yellowbird-upflap.png")
    ]
    IMGS = [pygame.transform.scale_by(img, BIRD_SCALE) for img in RAW_IMGS]

    MAX_ROTATION = 25
    ROT_VEL = 20
    ANIMATION_TIME = 5

    def __init__(self, x, y):
        self.x = x
        self.y = y
        self.tilt = 0
        self.tick_count = 0
        self.vel = 0          # initial jump velocity
        self.curr_vel = 0     # instantaneous velocity for phase space
        self.height = self.y
        self.img_count = 0
        self.img = self.IMGS[0]

    def jump(self):
        self.vel = -8.5
        self.tick_count = 0
        self.height = self.y

    def move(self):
        self.tick_count += 1
        displacement = self.vel * self.tick_count + 1.2 * self.tick_count**2

        if displacement >= 16:
            displacement = 16
        if displacement < 0:
            displacement -= 2

        # save instantaneous velocity
        self.curr_vel = displacement

        self.y = self.y + displacement

        if displacement < 0 or self.y < self.height + 50:
            if self.tilt < self.MAX_ROTATION:
                self.tilt = self.MAX_ROTATION
        else:
            if self.tilt > -90:
                self.tilt -= self.ROT_VEL

    def draw(self, win):
        self.img_count += 1
        self.img = self.IMGS[(self.img_count // self.ANIMATION_TIME) % 3]

        rotated_image = pygame.transform.rotate(self.img, self.tilt)
        new_rect = rotated_image.get_rect(center=self.img.get_rect(topleft=(self.x, self.y)).center)
        win.blit(rotated_image, new_rect.topleft)

    def get_mask(self):
        return pygame.mask.from_surface(self.img)
