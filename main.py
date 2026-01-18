import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import ast
import urllib.request
import os

def load_image_from_url(url):
    """
    Downloads and opens an image from a URL.
    """
    try:
        with urllib.request.urlopen(url) as response:
            return Image.open(response)
    except Exception as e:
        print(f"Error loading image from {url}: {e}")
        return None

def get_user_kernel():
    """
    Prompts the user to input a convolution kernel (matrix).
    Parses the input and normalizes the kernel so elements sum to 1 (if sum != 0).
    """
    try:
        kernel_str = input("Enter kernel (e.g., [[1,1,1],[1,1,1],[1,1,1]]): ")
        # Parse list of lists from string
        kernel = np.array(ast.literal_eval(kernel_str), dtype=float)
        
        # Normalize kernel
        if np.sum(kernel) != 0:
            kernel = kernel / np.sum(kernel)
            
        print("Used filter (normalized):\n", kernel)
        return kernel
    except Exception as e:
        print(f"Error entering filter: {e}")
        return None

def preprocess_image(img):
    if img.mode != "L":
        img = img.convert("L")
    
    return np.array(img, dtype=float)

def apply_convolution(img_array, kernel):
    """
    The linear filtration (convolution) operation takes each pixel from the image
    and replaces it with a weighted sum of the values of neighboring pixels, defined
    by the filter kernel.
    """
    h, w = img_array.shape
    kh, kw = kernel.shape
    
    # Calculate padding size based on kernel dimensions
    pad_h = kh // 2
    pad_w = kw // 2
    
    # Initialize output image
    filtered = np.zeros_like(img_array)
    
    # Pad the original image symmetrically to handle edges
    padded = np.pad(img_array, ((pad_h, pad_h), (pad_w, pad_w)), mode='symmetric')
    
    # Perform Convolution
    for i in range(h):
        for j in range(w):
            # Extract local window (region of interest)
            region = padded[i:i+kh, j:j+kw]
            
            # Element-wise multiplication and sum
            value = np.sum(region * kernel)
            
            filtered[i, j] = value
            
    # Clip values to [0, 255] and convert back to uint8
    filtered = np.clip(filtered, 0, 255)
    return filtered.astype(np.uint8)

def visualize_results(original, filtered):
    """
    Plots the original and filtered images for comparison.
    """
    plt.rcParams['figure.figsize'] = (10, 5)
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))

    ax[0].imshow(original, cmap='gray')
    ax[0].set_title("Original Image")
    ax[0].axis("off")

    ax[1].imshow(filtered, cmap='gray')
    ax[1].set_title("After Linear Filtration")
    ax[1].axis("off")

    plt.tight_layout()
    plt.show()

def save_result(filtered_img, filename="filtered_output.png"):
    """
    Saves the processed image to the current working directory.
    """
    print("Current directory is:", os.getcwd())
    try:
        Image.fromarray(filtered_img).save(filename)
        print(f"Filtered image saved as: {filename}")
    except Exception as e:
        print(f"Error saving image: {e}")

def main():
    url = "https://encrypted-tbn0.gstatic.com/images?q=tbn:ANd9GcQ_DjOsKamJKeMCsgUravZ578xtox7cwuaIgQ&s"
    
    img = load_image_from_url(url)
    if img is None:
        return

    kernel = get_user_kernel()
    if kernel is None:
        return

    img_array = preprocess_image(img)

    print("Applying linear filtration...")
    filtered_uint8 = apply_convolution(img_array, kernel)

    visualize_results(img_array, filtered_uint8)

    save_result(filtered_uint8)

if __name__ == "__main__":
    main()
