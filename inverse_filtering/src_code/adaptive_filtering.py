import os
from pathlib import Path
import cv2
import numpy as np
import matplotlib.pyplot as plt


def compute_image_spectrum(image_path, target_shape=None, log_scale=True):
    """Loads image in grayscale, optionally resizes to match fingerprint, and computes FFT."""
    img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Could not load image at {image_path}")

    # Resize the image if it doesn't match the mean spectrum
    if target_shape is not None and img.shape != target_shape:
        img = cv2.resize(img, (target_shape[1], target_shape[0]), interpolation=cv2.INTER_AREA)

    img = img.astype(np.float32) / 255.0

    # Compute 2D FFT & shift zero-frequency to center
    f_transform = np.fft.fft2(img)
    f_shift = np.fft.fftshift(f_transform)
    spectrum = np.abs(f_shift)

    if log_scale:
        spectrum = np.log1p(spectrum)

    return spectrum





def create_adaptive_filter(mean_real_spectrum, synth_spectrum,
                           num_stds=3, sigma=1.0,
                           save_path="adaptive_filter_mask.png"):
    if mean_real_spectrum.shape != synth_spectrum.shape:
        raise ValueError("Shape mismatch")

    # Calculate positive spectral differences
    difference_map = np.maximum(
        synth_spectrum - mean_real_spectrum, 0.0
    )

    # Threshold using mean and standard deviation
    diff_mean = np.mean(difference_map)
    diff_std = np.std(difference_map)

    adaptive_threshold = diff_mean + (num_stds * diff_std)

    # Create binary notch mask
    filter_mask = (
        difference_map > adaptive_threshold
    ).astype(np.float32)

    # Enforce conjugate symmetry
    h, w = filter_mask.shape

    rows = (2 * (h // 2) - np.arange(h)) % h
    cols = (2 * (w // 2) - np.arange(w)) % w

    symmetric_mask = filter_mask[np.ix_(rows, cols)]

    filter_mask = np.maximum(
        filter_mask, symmetric_mask
    )

    # Gaussian smoothing to soften notch boundaries
    filter_mask = cv2.GaussianBlur(
        filter_mask,
        (3, 3),
        sigmaX=sigma,
        sigmaY=sigma
    )

    # Save mask
    cv2.imwrite(
        str(save_path),
        np.clip(filter_mask * 255, 0, 255).astype(np.uint8)
    )

    return difference_map, filter_mask, adaptive_threshold




def reconstruct_cleaned_image(original_img_path, filter_mask, target_shape=None):
    """Applies the mask to the raw complex FFT data and reconstructs the spatial image using iFFT."""
    # 1. Load and prepare original image
    img = cv2.imread(str(original_img_path), cv2.IMREAD_GRAYSCALE)
    if target_shape is not None and img.shape != target_shape:
        img = cv2.resize(img, (target_shape[1], target_shape[0]), interpolation=cv2.INTER_AREA)
    img = img.astype(np.float32) / 255.0

    # Compute the raw, complex FFT (preserving phase data, no log scale)
    f_transform = np.fft.fft2(img)
    f_shift = np.fft.fftshift(f_transform)

    # Apply the attenuator mask directly to the complex data 
    attenuated_f_shift = f_shift * (1.0 - filter_mask)

    # Perform Inverse FFT to reconstruct the image
    f_ishift = np.fft.ifftshift(attenuated_f_shift)
    img_back = np.fft.ifft2(f_ishift)
    
    # Extract real spatial data and clip to valid 0-1 pixel range
    img_reconstructed = np.real(img_back)
    img_reconstructed = np.clip(img_reconstructed, 0.0, 1.0)

    return img, img_reconstructed


def visualize_filtering(original_img, cleaned_img, mean_spectrum, synth_spectrum,
                        filter_mask, image_name, save_path):

    fig, axes = plt.subplots(2, 3, figsize=(18, 11))

    # Original fingerprint
    axes[0, 0].imshow(original_img, cmap="gray")
    axes[0, 0].set_title("Original CycleGAN Fingerprint")

    # Reconstructed fingerprint
    axes[0, 1].imshow(cleaned_img, cmap="gray")
    axes[0, 1].set_title("Filtered Fingerprint")

    # Mean reference spectrum
    im2 = axes[0, 2].imshow(mean_spectrum, cmap="viridis")
    axes[0, 2].set_title("Mean Spoofed Spectrum")
    plt.colorbar(im2, ax=axes[0, 2], fraction=0.046)

    # Synthetic spectrum
    im3 = axes[1, 0].imshow(synth_spectrum, cmap="viridis")
    axes[1, 0].set_title("CycleGAN Spectrum")
    plt.colorbar(im3, ax=axes[1, 0], fraction=0.046)

    # FFT of filtered fingerprint
    filtered_fft = np.fft.fftshift(np.fft.fft2(cleaned_img))
    filtered_fft_magnitude = np.log1p(np.abs(filtered_fft))

    im4 = axes[1, 1].imshow(filtered_fft_magnitude, cmap="viridis")
    axes[1, 1].set_title("FFT of Filtered Fingerprint")
    plt.colorbar(im4, ax=axes[1, 1], fraction=0.046)

    # Binary notch mask
    axes[1, 2].imshow(filter_mask, cmap="gray", vmin=0, vmax=1)
    axes[1, 2].set_title(
        f"Binary Notch Mask "
        f"({np.mean(filter_mask == 1) * 100:.2f}% removed)"
    )

    for ax in axes.flat:
        ax.axis("off")

    fig.suptitle(
        f"Adaptive Frequency Filtering: {image_name}",
        fontsize=15
    )

    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)



if __name__ == "__main__":
    # Paths 
    # Script directory
    SCRIPT_DIR = Path(__file__).resolve().parent

    # Dataset directory
    DATASET_DIR = SCRIPT_DIR.parents[2] / "pad_dataset" / "scut"

    # Output directory
    OUTPUT_DIR = DATASET_DIR / "inv_synthetic"

    # Input and output folders
    INPUT_GAN_FOLDER = DATASET_DIR / "synthetic" / "dritGAN"
    OUTPUT_GAN_FOLDER = OUTPUT_DIR / "dritGAN"

    # Mean spoofed spectrum
    MEAN_REAL_SPECTRUM_PATH = (
        SCRIPT_DIR.parent / "gan_noise" / "scut_fingerprint_spoofed.npy"
    )

    # Create output directory
    OUTPUT_GAN_FOLDER.mkdir(parents=True, exist_ok=True)

    # Check paths
    if not INPUT_GAN_FOLDER.exists():
        raise FileNotFoundError(f"Input folder not found: {INPUT_GAN_FOLDER}")

    if not MEAN_REAL_SPECTRUM_PATH.exists():
        raise FileNotFoundError(
            f"Mean spectrum not found: {MEAN_REAL_SPECTRUM_PATH}"
        )

    # Load the pre-calculated Mean Real Spectrum once (outside the loop for efficiency)
    try:
        mean_real_spectrum = np.load(MEAN_REAL_SPECTRUM_PATH)
        if mean_real_spectrum.ndim > 2:
            mean_real_spectrum = np.squeeze(mean_real_spectrum)
    except FileNotFoundError:
        raise FileNotFoundError(f"Mean real spectrum not found at {MEAN_REAL_SPECTRUM_PATH}")

    # Get all valid image files in the input folder
    valid_extensions = (".png", ".jpg", ".jpeg", ".bmp", ".tiff")
    image_paths = [p for p in INPUT_GAN_FOLDER.iterdir() if p.suffix.lower() in valid_extensions]

    print(f"Found {len(image_paths)} images to process in {INPUT_GAN_FOLDER}")

    # Loop through each image and process
    for img_path in image_paths:
        print(f"Processing: {img_path.name}")
        try:
            # Compute magnitude spectrum for the target synthetic image
            synth_spectrum = compute_image_spectrum(
                img_path,
                target_shape=mean_real_spectrum.shape
            )

            # Compute difference and generate the adaptive filter
            difference_map, filter_mask, threshold_val = create_adaptive_filter(
                mean_real_spectrum, 
                synth_spectrum, 
                num_stds=1,
                save_path="adaptive_filter_mask.png" 
            )

            # Apply the mask to the raw complex FFT and reconstruct the spatial image
            original_spatial_img, cleaned_spatial_img = reconstruct_cleaned_image(
                img_path, 
                filter_mask, 
                target_shape=mean_real_spectrum.shape
            )
            print_image = False
            if print_image:
                diagnostic_path = (OUTPUT_GAN_FOLDER / f"{img_path.stem}_diagnostics.png")
                visualize_filtering(
                original_img=original_spatial_img,
                cleaned_img=cleaned_spatial_img,
                mean_spectrum=mean_real_spectrum,
                synth_spectrum=synth_spectrum,
                filter_mask=filter_mask,
                image_name=img_path.name,
                save_path=diagnostic_path
                )

            # Save the denoised image to the new output folder
            output_file_path = OUTPUT_GAN_FOLDER / img_path.name
            cleaned_uint8 = (cleaned_spatial_img * 255.0).astype(np.uint8)
            cv2.imwrite(str(output_file_path), cleaned_uint8)

        except Exception as e:
            print(f"Error processing {img_path.name}: {e}")

    print(f"Batch processing complete! All denoised images saved to: {OUTPUT_GAN_FOLDER}")