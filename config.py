"""Configuration module for the Streamlit ML portfolio application."""

from pathlib import Path

# Get the root directory of the project
PROJECT_ROOT = Path(__file__).parent.absolute()

# Define paths
MODELS_DIR = PROJECT_ROOT / "models"
ASSETS_DIR = PROJECT_ROOT / "assets"
IMAGES_DIR = ASSETS_DIR / "images"

def get_model_path(model_name: str) -> Path:
    """
    Get the full path to a model file.

    Args:
        model_name: Name of the model file

    Returns:
        Path object pointing to the model
    """
    return MODELS_DIR / model_name

def model_exists(model_name: str) -> bool:
    """Check if a model file exists."""
    return get_model_path(model_name).exists()

def get_image_path(image_name: str) -> Path:
    """
    Get the full path to an image file.

    Args:
        image_name: Name of the image file

    Returns:
        Path object pointing to the image
    """
    return IMAGES_DIR / image_name

def image_exists(image_name: str) -> bool:
    """Check if an image file exists."""
    return get_image_path(image_name).exists()
