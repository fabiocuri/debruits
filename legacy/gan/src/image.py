import cv2
import numpy as np
import yaml
from PIL import Image, ImageOps
from scipy.ndimage import laplace
from skimage.color import label2rgb
from skimage.segmentation import slic


class ImageClass:
    """Reads an image and applies an artistic filter for pix2pix preprocessing."""

    def __init__(self, image):
        self.config = yaml.load(open("config.yaml"), Loader=yaml.FullLoader)
        self.image = image
        self.IMAGE_DIM = self.config["image_config"]["DIM"]
        self.BLUR = self.config["image_config"]["BLUR"]
        self.resize()

    def resize(self):
        self.image = cv2.resize(
            self.image,
            (self.IMAGE_DIM, self.IMAGE_DIM),
            interpolation=cv2.INTER_LINEAR,
        )

    def apply_filter(self, FILTER):
        if FILTER == "original":
            pass  # no transformation

        elif "slic" in FILTER:
            n_segments = int(FILTER.split("-")[1])
            self.image_slic = slic(self.image, n_segments=n_segments, compactness=1)
            self.image = label2rgb(self.image_slic, self.image, kind="avg")

        elif FILTER == "solarize":
            self.image = np.array(ImageOps.solarize(Image.fromarray(self.image), threshold=130))

        elif FILTER == "color":
            self.image = cv2.cvtColor(self.image, cv2.COLOR_BGR2HSV)

        elif FILTER == "gaussian":
            self.image = laplace(self.image)

        elif FILTER == "edges":
            self.image = np.stack((cv2.Canny(self.image, 100, 200, 100),) * 3, axis=-1)

        elif FILTER == "blur":
            self.image = cv2.blur(self.image, (self.BLUR, self.BLUR))

        elif FILTER == "sharpen":
            kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
            self.image = cv2.filter2D(src=self.image, ddepth=-1, kernel=kernel)

        elif FILTER == "special-input":
            self.image = laplace(cv2.blur(self.image, (self.BLUR, self.BLUR)))

        elif FILTER == "special-target":
            self.image = cv2.blur(cv2.bitwise_not(self.image), (self.BLUR, self.BLUR))

    def input_filter(self, INPUT_FILTER):
        self.apply_filter(INPUT_FILTER)

    def target_filter(self, TARGET_FILTER):
        self.apply_filter(TARGET_FILTER)
