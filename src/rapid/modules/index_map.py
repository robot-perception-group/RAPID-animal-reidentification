"""
index_map.py - what each row of the Annoy index belongs to.

Per index row (row i = Annoy item i):
- image: int32, the row's image as its number in the image table
- keypoints: n x 4 float32, the keypoint x, y, size and angle in
  preprocessed-image coordinates (for the match view and geometric checks)
- responses: n float32, the keypoint detection strength

The image table, one entry per image in the index, in index order:
- image_ids, identities: the image's name and its ID, as text exactly as
  given (e.g. "007" stays "007")
- image_number: {image name: its number}, built from image_ids

So the name and the ID are kept once per image, not once per row. The
descriptors are not copied: the Annoy index holds them
(``index.get_item_vector(i)``).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True, eq=False)
class IndexMap:
    """
    The index map of a database (see the module docstring for its fields).

    The arrays are converted to their types on creation, and their rules are
    checked: a ValueError is raised for rows of different lengths, an image
    number outside the table, a name twice in the table, or an image without
    rows. The fields cannot be replaced afterwards, so the rules hold for
    as long as the map exists.
    """

    image: np.ndarray
    image_ids: np.ndarray
    identities: np.ndarray
    keypoints: np.ndarray
    responses: np.ndarray
    image_number: dict = field(init=False, repr=False)

    def __post_init__(self):
        image = np.asarray(self.image, dtype=np.int32).reshape(-1)
        image_ids = np.asarray(self.image_ids, dtype=str).reshape(-1)
        identities = np.asarray(self.identities, dtype=str).reshape(-1)
        keypoints = np.asarray(self.keypoints, dtype=np.float32).reshape(-1, 4)
        responses = np.asarray(self.responses, dtype=np.float32).reshape(-1)
        if not len(image) == len(keypoints) == len(responses):
            raise ValueError(
                f"The index map rows do not fit together: {len(image)} image "
                f"numbers, {len(keypoints)} keypoints, {len(responses)} responses"
            )
        if len(image_ids) != len(identities):
            raise ValueError(
                f"The image table does not fit together: {len(image_ids)} image "
                f"names, {len(identities)} IDs"
            )
        if len(image) and (image.min() < 0 or image.max() >= len(image_ids)):
            raise ValueError(
                "An index map row points to an image that is not in the image table"
            )
        image_number = {name: number for number, name in enumerate(image_ids.tolist())}
        if len(image_number) != len(image_ids):
            raise ValueError("An image is in the index map's image table twice")
        if len(np.unique(image)) != len(image_ids):
            raise ValueError("An image of the index map's image table has no rows")
        # A frozen dataclass sets its own fields only through object
        for name, value in (
            ("image", image),
            ("image_ids", image_ids),
            ("identities", identities),
            ("keypoints", keypoints),
            ("responses", responses),
            ("image_number", image_number),
        ):
            object.__setattr__(self, name, value)

    @classmethod
    def from_rows(cls, identities: list, image_ids: list, keypoints: list) -> IndexMap:
        """
        The index map from one entry per index row, as build_db collects
        them: the row's ID, its image's name and its SIFT keypoint
        (cv2.KeyPoint). The images are numbered in the order they first
        appear; every row of an image must have the same ID.
        """
        if not len(identities) == len(image_ids) == len(keypoints):
            raise ValueError(
                "The length of identities, image_ids and keypoints must be the same."
            )

        image_number = {}  # image name -> number
        table_identities = []
        image = []
        for img_id, animal_id in zip(image_ids, identities, strict=True):
            number = image_number.setdefault(img_id, len(image_number))
            if number == len(table_identities):
                table_identities.append(animal_id)
            elif table_identities[number] != animal_id:
                raise ValueError(
                    f"Image {img_id} has rows with two IDs: "
                    f"{table_identities[number]} and {animal_id}"
                )
            image.append(number)

        points = np.array(
            [(kp.pt[0], kp.pt[1], kp.size, kp.angle) for kp in keypoints],
            dtype=np.float32,
        ).reshape(-1, 4)
        responses = np.array([kp.response for kp in keypoints], dtype=np.float32)
        return cls(image, list(image_number), table_identities, points, responses)

    def rows_of_image(self, image_id: str) -> list:
        """The index rows of one image, in order; empty if it is not in the
        index. The name must match exactly ("1_L_3.jpg" is not
        "z1_L_3.jpg")."""
        number = self.image_number.get(image_id)
        if number is None:
            return []
        return np.flatnonzero(self.image == number).tolist()

    def rows_of_identities(self, identities) -> list:
        """The index rows of every image of the given IDs (a list or set), in
        order; empty if they have none. IDs match exactly ("z1" is not
        "z10")."""
        wanted = np.asarray(list(identities), dtype=str)
        numbers = np.flatnonzero(np.isin(self.identities, wanted))
        return np.flatnonzero(np.isin(self.image, numbers)).tolist()

    def image_ids_of(self, rows) -> np.ndarray:
        """The image name of each of the given index rows."""
        return self.image_ids[self.image[rows]]

    def identities_of(self, rows) -> np.ndarray:
        """The ID of each of the given index rows."""
        return self.identities[self.image[rows]]
