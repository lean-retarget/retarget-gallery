"""How the objects look in the videos of render.py. The sources have no usable textures, so they are painted here.

A look is a set of maps over the surface of the object: colour, roughness, metalness and height. A `cylinder` map runs around an
axis of the object (columns) and along it (rows), a `sphere` map is one of longitude and latitude, and a `plane` map is seen along an
axis, the same from both sides: the next axis in the columns, the one after it in the rows. Only the picture changes: the
shapes are the ones of the simulation.

Objects that are round about an axis have marks that show their rotation about it, wherever the task tracks that rotation. The pen
of the two cases of fast pen spinning (`spinning_pen`) has none: there this rotation is neither known nor tracked.
"""

from dataclasses import dataclass, field
from functools import cache, partial
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial import cKDTree

TURN = 2 * np.pi


def rgb(code):
    return np.array([int(code[i:i + 2], 16) / 255 for i in (0, 2, 4)])


@dataclass
class Look:
    main: str  # the colour in a video without Blender
    color: np.ndarray  # sRGB, 0 to 1
    roughness: np.ndarray
    metallic: np.ndarray
    height: np.ndarray  # metres
    mapping: dict
    extra: dict = field(default_factory=dict)  # noise, sheen, coat, bevel: see blender_scene.py


class Canvas:
    """The maps of one object while they are painted. Regions are masks over the maps."""

    def __init__(self, main, roughness, metallic=0., *, axis=1, low=0., high=1., radius=.01, size=(2048, 1024), kind="cylinder"):
        rows, columns = size
        self.main, self.radius, self.axis, self.low, self.high, self.kind = main, radius, axis, low, high, kind
        self.angle = ((np.arange(columns) + .5) / columns - .5)[None] * TURN * np.ones((rows, 1))  # -pi to pi
        self.along = (low + (np.arange(rows) + .5) / rows * (high - low))[:, None] * np.ones((1, columns))  # metres, or the latitude
        self.across = (low + (np.arange(columns) + .5) / columns * (high - low))[None] * np.ones((rows, 1))  # only for a plane
        self.color = np.ones((rows, columns, 3)) * rgb(main)
        self.roughness, self.metallic = np.full((rows, columns), roughness), np.full((rows, columns), metallic)
        self.height = np.zeros((rows, columns))

    def paint(self, mask, color, roughness=None, metallic=None):
        mask = np.asarray(mask, dtype=float)
        self.color += mask[..., None] * (rgb(color) - self.color)
        for values, value in ((self.roughness, roughness), (self.metallic, metallic)):
            if value is not None:
                values += mask * (value - values)

    def sector(self, centre, width):
        """Angles within width/2 of the centre, in degrees."""
        return np.abs((np.degrees(self.angle) - centre + 180) % 360 - 180) < width / 2

    def span(self, start, stop):
        return (self.along >= start) & (self.along < stop)

    def text(self, words, along, angle, height):
        """Mask of a line of text: along the axis of a cylinder, along the equator of a sphere. Height in metres."""
        font = ImageFont.load_default(size=200)
        left, top, right, bottom = font.getbbox(words)
        picture = Image.new("L", (right - left, bottom - top))
        ImageDraw.Draw(picture).text((-left, -top), words, fill=255, font=font)
        scale = height / picture.height
        length, around = picture.width * scale, height / self.radius
        if self.kind == "cylinder":
            x = (self.along - along + length / 2) / length
            y = (((self.angle - np.radians(angle) + np.pi) % TURN) - np.pi) / around + .5
        else:
            x = (((self.angle - np.radians(angle) + np.pi) % TURN) - np.pi) * np.cos(self.along) * self.radius / length + .5
            y = .5 - (self.along - along) / around
        pixels = np.asarray(picture) / 255
        inside = (x >= 0) & (x < 1) & (y >= 0) & (y < 1)
        return np.where(inside, pixels[(y.clip(0, .9999) * picture.height).astype(int), (x.clip(0, .9999) * picture.width).astype(int)], 0)

    def distance(self, points):
        """Distance from every place of a unit sphere to the nearest of these points."""
        flat = np.cos(self.along)
        places = np.stack([flat * np.cos(self.angle), flat * np.sin(self.angle), np.sin(self.along)], axis=-1)
        return cKDTree(points).query(places.reshape(-1, 3), workers=8)[0].reshape(self.angle.shape)

    def finish(self, **extra):
        mapping = dict(kind=self.kind, axis=self.axis, low=self.low, high=self.high)
        return Look(self.main, self.color, self.roughness, self.metallic, self.height, mapping, extra)


def ball(main, roughness, radius):
    return Canvas(main, roughness, axis=2, low=-np.pi / 2, high=np.pi / 2, radius=radius, kind="sphere", size=(1024, 2048))


def felt_pen():
    """A felt-tip pen with white stripes along the barrel, along x."""
    c = Canvas("1D4FA8", .3, axis=0, low=-.11, high=.11, radius=.0075)
    for centre, width in ((0, 34), (62, 12), (-62, 12), (180, 80)):
        c.paint(c.sector(centre, width), "F4F4F0")
    c.paint(c.text("FINELINER 0.4", 0., 180., .0058), "1D4FA8")
    c.paint(~c.span(-.0835, .0925), "16181C", .35)  # cap and plug
    c.paint(c.span(-.0850, -.0835) | c.span(.0925, .0940), "C9CCD0", .25, 1.)
    c.paint(~c.span(-.0850, .0940) & c.sector(0, 34), "F4F4F0")
    return c.finish(coat=.4, bevel=.0008)


def spinning_pen():
    """The pen for pen spinning in the recordings: red with a white band, the same from all sides."""
    c = Canvas("C4122B", .38, low=-.1256, high=.1256, radius=.0065)
    c.paint(c.span(-.0085, .0085), "F5F5F2", .45)
    c.paint(~c.span(-.1236, .1236), "8E0C1E", .5)
    return c.finish(coat=.25)


def marker():
    """A whiteboard marker with its cap on the back end, the writing end at -y."""
    c = Canvas("F1F1EC", .32, low=-.065, high=.065, radius=.0083)
    label = c.span(-.047, .0265)
    c.paint(label & c.sector(0, 190), "17191D", .34)
    c.paint(label & (c.sector(99, 9) | c.sector(-99, 9)), "E2572B", .34)
    c.paint(c.text("MARKER", -.010, 0., .0088), "F4F4F0")
    c.paint(c.text("dry erase", -.010, 180., .0052), "17191D")
    c.paint(c.span(.0283, .07), "17191D", .36)  # cap
    c.paint(c.span(.0283, .07) & c.sector(0, 26), "F1F1EC", .36)
    c.paint(c.span(-.07, -.0572), "17191D", .5)  # writing end
    return c.finish(coat=.3)


def tennis_ball():
    c = ball("B4D200", .95, .0335)
    t = np.linspace(0, TURN, 1500, endpoint=False)
    seam = np.stack([.75 * np.cos(t) + .25 * np.cos(3 * t), .75 * np.sin(t) - .25 * np.sin(3 * t), np.sqrt(.75) * np.sin(2 * t)], axis=1)
    distance = c.distance(seam)
    edge = np.clip((.085 - distance) / .012, 0, 1)
    c.paint(edge, "F3F3EC", .8)
    c.height -= .0007 * edge
    for longitude in (45, 135, 225, 315):  # between the two arcs of the seam
        c.paint(.85 * c.text("4", .35 if longitude in (135, 315) else -.35, longitude, .010), "20242A")
    return c.finish(sheen=.15, noise=dict(scale=900., height=.00035, color=.16, off=edge))


def golf_ball(c):
    """Dimples at the 362 points of a subdivided icosahedron."""
    g = (1 + 5 ** .5) / 2
    corners = np.array([p for a in (-1, 1) for b in (-g, g) for p in ((0, a, b), (a, b, 0), (b, 0, a))])
    near = np.linalg.norm(corners[:, None] - corners[None], axis=2) < 2.01
    points = [(i * corners[p] + j * corners[q] + (6 - i - j) * corners[r]) for p in range(12) for q in range(p) for r in range(q)
              if near[p, q] and near[q, r] and near[p, r] for i in range(7) for j in range(7 - i)]
    points = np.unique(np.round(points / np.linalg.norm(points, axis=1, keepdims=True), 6), axis=0)
    distance = c.distance(points)
    c.height -= .00032 * np.clip(1 - (distance / .088) ** 2, 0, 1) ** .8
    return c.finish(coat=.5)


def golf_ball_lines():
    """White, with the three lines around the ball that help to aim."""
    c = ball("F4F4F1", .28, .02135)
    c.paint(np.abs(c.along) < .055, "D3202E")
    c.paint((np.abs(c.along) > .115) & (np.abs(c.along) < .215), "1B3F94")
    for longitude in (0, 180):
        c.paint(c.text("3", .62, longitude, .0075), "15171B")
    c.paint(c.text("TOUR", -.55, 90, .0052) + c.text("TOUR", -.55, -90, .0052), "15171B")
    return golf_ball(c)


def golf_ball_halves():
    """A matte ball with a yellow and a blue half."""
    c = ball("E8D200", .42, .02135)
    c.paint(c.along < 0, "1F56B5")
    for longitude in (0, 120, 240):
        c.paint(c.text("1", .6, longitude, .0075), "15171B")
        c.paint(c.text("TOUR", -.45, longitude + 60, .0052), "F4F4F1")
    return golf_ball(c)


def scissors():
    """Steel blades along +x, red plastic handles, which stand out from a black hand."""
    c = Canvas("C4122B", .42, axis=0, low=-.105, high=.105, radius=.01)
    c.paint(c.span(-.020, .2), "C9CCD1", .34, 1.)
    return c.finish()


def hammer():
    """Steel head at +y, a yellow fibreglass shaft and a blue rubber grip."""
    c = Canvas("E6CA00", .36, low=-.136, high=.136, radius=.012)
    c.paint(c.along < .0015, "1D4FA8", .62)
    c.paint(c.along > .0868, "AEB3B9", .27, 1.)
    return c.finish()


def screwdriver():
    """Red handle with black rubber panels, blade of chrome steel at +y."""
    c = Canvas("C8171F", .3, low=0., high=.206, radius=.0165)
    handle = c.span(.0085, .083)
    c.paint(handle & (c.sector(90, 95) | c.sector(-90, 95)), "1B1D20", .62)
    c.paint(handle & c.sector(0, 30), "F2F2EE", .34)
    c.paint(c.text("PH2 x 100", .044, 180., .0085), "F2F2EE", .34)
    c.paint(c.span(.083, .0925), "1B1D20", .55)
    c.paint(c.along > .1125, "C6C9CE", .2, 1.)
    c.paint(c.along > .192, "3A3D42", .4, 1.)
    return c.finish()


def nut():
    """Black oxide steel, with the line of paint that shows whether a nut has turned."""
    c = Canvas("2A2C30", .34, .75, low=-.0132, high=.0132, radius=.0245, size=(512, 2048))
    c.paint(c.sector(NUT_MARK, 28), "ECD600", .5, 0.)
    c.paint(c.sector(NUT_MARK + 180, 14), "F4F4F0", .5, 0.)
    return c.finish(bevel=.0012)


NUT_MARK = 0.


def bolt():
    """Threaded rod of black oxide steel in a yellow block."""
    c = Canvas("E2C600", .5, low=-.1044, high=.1044, radius=.015, size=(4096, 512))
    rod = c.along > .0039
    c.paint(rod, "2A2C30", .36, .75)
    phase = (c.along / .0035 + c.angle / TURN) % 1
    c.height += np.where(rod & (c.along < .1035), .0011 * np.abs(2 * phase - 1), .0011)
    return c.finish(bevel=.003)


LOOKS = {f.__name__: cache(f) for f in (felt_pen, spinning_pen, marker, tennis_ball, golf_ball_lines, golf_ball_halves, scissors, hammer,
                                 screwdriver, nut, bolt)}



# The Wuji Hand 2 in its soft glove, which wraps the front and the back: the `right_with_glove` version of
# https://github.com/wuji-technology/wuji-description, with its logo (wuji_logo.png). Only the nails are silver.
def wuji_glove(side=None):
    """The cloth of the glove; with a side (1 right, -1 left) the one of the palm, seen along y, with the logo on the back."""
    if side:
        c = Canvas("2C2D31", .85, axis=1, low=-.09, high=.05, kind="plane", size=(2048, 2048))
        logo = Image.open(Path(__file__).with_name("wuji_logo.png"))
        x, z = c.along + .0081 * side, c.across + .0332  # from its middle, where the model of the maker has it
        column, row = .5 - (x + .045 * side * z) / .0309, .5 - (.045 * side * x - z) / .0085
        inside = (column >= 0) & (column < 1) & (row >= 0) & (row < 1)
        pixels = np.asarray(logo) / 255
        mask = np.where(inside, pixels[(row.clip(0, .9999) * logo.height).astype(int), (column.clip(0, .9999) * logo.width).astype(int)], 0)
        c.paint(mask, "F4F4F2", .6)
    else:
        c, mask = Canvas("2C2D31", .85, axis=2, size=(8, 8)), np.zeros((8, 8))
    return c.finish(sheen=.12, noise=dict(scale=1500., height=.00016, color=.3, off=mask))


LOOKS |= dict(wuji_glove=cache(wuji_glove), wuji_glove_right=cache(partial(wuji_glove, 1)), wuji_glove_left=cache(partial(wuji_glove, -1)))
