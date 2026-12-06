"""Register S3231 scans to the reference template."""
import cv2
import numpy as np
from PIL import Image

from .preprocessing import oriented_grayscale


class RegistrationError(ValueError):
    """The scan could not be aligned with sufficient confidence."""


class TemplateRegistration:
    def __init__(self, template, max_side=None):
        self.width, self.height = template.size
        self.max_side = max_side
        self.detector = cv2.SIFT_create(nfeatures=3000)
        self.matcher = cv2.BFMatcher(cv2.NORM_L2)
        gray = np.ascontiguousarray(template.convert("L"))
        self.keypoints, self.descriptors = self.detector.detectAndCompute(gray, None)
        if self.descriptors is None:
            raise RegistrationError("The reference template has no detectable features.")

    def align(self, image):
        pixels = oriented_grayscale(image)
        image_height, image_width = pixels.shape
        feature_image = pixels
        if self.max_side and max(pixels.shape) > self.max_side:
            scale = self.max_side / max(pixels.shape)
            feature_image = cv2.resize(
                pixels, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
            )
        keypoints, descriptors = self.detector.detectAndCompute(feature_image, None)
        if descriptors is None:
            raise RegistrationError("The input has no detectable features.")

        pairs = self.matcher.knnMatch(descriptors, self.descriptors, k=2)
        matches = [pair[0] for pair in pairs if len(pair) == 2
                   and pair[0].distance < 0.75 * pair[1].distance]
        if len(matches) < 12:
            raise RegistrationError("Too few features match the S3231 template.")

        feature_height, feature_width = feature_image.shape
        source = np.float32([keypoints[m.queryIdx].pt for m in matches])
        source *= [image_width / feature_width, image_height / feature_height]
        target = np.float32([self.keypoints[m.trainIdx].pt for m in matches])
        transform, inliers = cv2.findHomography(source, target, cv2.RANSAC, 3.0)
        if transform is None or np.count_nonzero(inliers) < 12:
            raise RegistrationError("Could not estimate a reliable page transform.")

        verified = target[inliers.ravel().astype(bool)]
        span = np.ptp(verified, axis=0) / [self.width, self.height]
        if np.count_nonzero(inliers) / len(matches) < 0.30 or np.any(span < 0.45):
            raise RegistrationError("Reliable matches do not cover enough of the page.")

        if image.size == (self.width, self.height):
            corners = np.float32([[[0, 0], [self.width - 1, 0],
                                   [self.width - 1, self.height - 1], [0, self.height - 1]]])
            mapped = cv2.perspectiveTransform(corners, transform)
            if np.max(np.linalg.norm(mapped - corners, axis=2)) < 1.0:
                return Image.fromarray(pixels)

        aligned = cv2.warpPerspective(
            pixels, transform, (self.width, self.height),
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=255,
        )
        return Image.fromarray(aligned)
