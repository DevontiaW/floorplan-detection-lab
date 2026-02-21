"""CubiCasa5k dataset loading and YOLO format conversion utilities."""

from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image
from svgpathtools import svg2paths2
from tqdm import tqdm


# CubiCasa5k annotation classes mapped to integer IDs
CLASS_NAMES = ["wall", "door", "window", "room", "stair"]
CLASS_TO_ID = {name: i for i, name in enumerate(CLASS_NAMES)}

# SVG layer names in CubiCasa5k annotations mapped to our class names.
# CubiCasa uses specific id/class attributes in SVG groups.
SVG_LAYER_MAP = {
    "Wall": "wall",
    "Railing": "wall",
    "Door": "door",
    "Window": "window",
    "Room": "room",
    "Space": "room",
    "Stair": "stair",
}


class CubiCasaDataset:
    """Loader and converter for the CubiCasa5k floor plan dataset.

    Expected directory layout after download:
        data_root/
            train/
                0/  F1_original.png, model.svg
                1/  ...
            val/
                ...
            test/
                ...
    """

    def __init__(self, data_root: str | Path):
        self.data_root = Path(data_root)
        if not self.data_root.exists():
            raise FileNotFoundError(
                f"Data root not found: {self.data_root}. "
                "See docs/DATASET_GUIDE.md for download instructions."
            )

    # ------------------------------------------------------------------
    # Discovery
    # ------------------------------------------------------------------

    def get_samples(self, split: str = "train") -> list[Path]:
        """Return sorted list of sample directories for a given split."""
        split_dir = self.data_root / split
        if not split_dir.exists():
            raise FileNotFoundError(f"Split directory not found: {split_dir}")
        return sorted(
            [d for d in split_dir.iterdir() if d.is_dir()],
            key=lambda p: int(p.name) if p.name.isdigit() else p.name,
        )

    def get_class_names(self) -> list[str]:
        """Return the list of detection class names."""
        return list(CLASS_NAMES)

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    def load_image(
        self, sample_dir: Path, variant: str = "F1_original.png"
    ) -> Image.Image:
        """Load a floor plan image from a sample directory."""
        img_path = sample_dir / variant
        if not img_path.exists():
            # Fall back to scaled version
            img_path = sample_dir / "F1_scaled.png"
        if not img_path.exists():
            raise FileNotFoundError(f"No image found in {sample_dir}")
        return Image.open(img_path).convert("RGB")

    # ------------------------------------------------------------------
    # SVG Parsing
    # ------------------------------------------------------------------

    def parse_svg_annotation(
        self, sample_dir: Path
    ) -> list[dict]:
        """Parse model.svg and extract bounding boxes per class.

        Returns a list of dicts with keys: class_name, class_id, bbox
        where bbox is (x_min, y_min, x_max, y_max) in pixel coordinates.
        """
        svg_path = sample_dir / "model.svg"
        if not svg_path.exists():
            return []

        try:
            paths, attributes, svg_attrs = svg2paths2(str(svg_path))
        except Exception:
            # Some SVGs in CubiCasa5k are malformed
            return []

        annotations = []
        for path, attr in zip(paths, attributes):
            # Determine class from SVG attributes
            class_name = self._classify_svg_element(attr)
            if class_name is None:
                continue

            # Extract bounding box from path
            try:
                xmin, xmax, ymin, ymax = path.bbox()
            except (ValueError, ZeroDivisionError):
                continue

            # Skip degenerate boxes
            if xmax - xmin < 1 or ymax - ymin < 1:
                continue

            annotations.append(
                {
                    "class_name": class_name,
                    "class_id": CLASS_TO_ID[class_name],
                    "bbox": (float(xmin), float(ymin), float(xmax), float(ymax)),
                }
            )

        return annotations

    def _classify_svg_element(self, attr: dict) -> Optional[str]:
        """Map an SVG element's attributes to a class name."""
        # Check id, class, and style attributes for layer hints
        for key in ("id", "class", "style", "data-name"):
            value = attr.get(key, "")
            for svg_key, class_name in SVG_LAYER_MAP.items():
                if svg_key.lower() in value.lower():
                    return class_name
        return None

    # ------------------------------------------------------------------
    # YOLO Conversion
    # ------------------------------------------------------------------

    def convert_to_yolo_format(
        self,
        sample_dir: Path,
        image_size: Optional[tuple[int, int]] = None,
    ) -> list[str]:
        """Convert a sample's SVG annotations to YOLO format lines.

        Each line: class_id x_center y_center width height
        All values normalized to [0, 1] relative to image dimensions.
        """
        if image_size is None:
            img = self.load_image(sample_dir)
            img_w, img_h = img.size
        else:
            img_w, img_h = image_size

        annotations = self.parse_svg_annotation(sample_dir)
        lines = []

        for ann in annotations:
            xmin, ymin, xmax, ymax = ann["bbox"]

            # Clamp to image bounds
            xmin = max(0, min(xmin, img_w))
            xmax = max(0, min(xmax, img_w))
            ymin = max(0, min(ymin, img_h))
            ymax = max(0, min(ymax, img_h))

            # Normalize
            x_center = ((xmin + xmax) / 2) / img_w
            y_center = ((ymin + ymax) / 2) / img_h
            w = (xmax - xmin) / img_w
            h = (ymax - ymin) / img_h

            # Skip tiny boxes
            if w < 0.001 or h < 0.001:
                continue

            lines.append(
                f"{ann['class_id']} {x_center:.6f} {y_center:.6f} {w:.6f} {h:.6f}"
            )

        return lines

    def convert_split(
        self,
        split: str,
        output_dir: Path,
        img_output_dir: Optional[Path] = None,
    ) -> dict:
        """Convert an entire split to YOLO format.

        Creates label .txt files in output_dir/labels/{split}/
        and optionally copies/symlinks images to output_dir/images/{split}/.

        Returns stats dict with counts.
        """
        samples = self.get_samples(split)

        label_dir = output_dir / "labels" / split
        label_dir.mkdir(parents=True, exist_ok=True)

        if img_output_dir is None:
            img_output_dir = output_dir / "images" / split
        img_output_dir.mkdir(parents=True, exist_ok=True)

        stats = {"total": 0, "with_annotations": 0, "total_boxes": 0}

        for sample_dir in tqdm(samples, desc=f"Converting {split}"):
            stats["total"] += 1

            # Load image to get dimensions
            try:
                img = self.load_image(sample_dir)
            except FileNotFoundError:
                continue

            img_w, img_h = img.size
            lines = self.convert_to_yolo_format(sample_dir, (img_w, img_h))

            sample_name = f"{split}_{sample_dir.name}"

            # Save label file
            label_path = label_dir / f"{sample_name}.txt"
            label_path.write_text("\n".join(lines))

            # Copy image
            img_path = img_output_dir / f"{sample_name}.png"
            img.save(img_path)

            if lines:
                stats["with_annotations"] += 1
                stats["total_boxes"] += len(lines)

        return stats
