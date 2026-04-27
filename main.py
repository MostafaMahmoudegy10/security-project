# Import the math module so we can use gcd() for Affine key validation.
import math
# Import random so we can build a repeatable S-Box from a seed text.
import random
# Import tkinter and rename it as tk for shorter GUI code.
import tkinter as tk
# Import Path to work with file paths in a clean way.
from pathlib import Path
# Import tkinter helpers for file dialogs, popup messages, and themed widgets.
from tkinter import filedialog, messagebox, ttk

# Import NumPy because it makes byte and pixel processing fast and simple.
import numpy as np
# Import Pillow tools for opening, resizing, displaying, and saving images.
from PIL import Image, ImageOps, ImageTk


# Store the algorithm names in one place so the combo box can use them.
ALGORITHMS = (
    "Caesar Cipher",
    "Affine Cipher",
    "S-Box",
    "Playfair Cipher",
)


# Read an image from disk and convert it into a Pillow image and a NumPy array.
def load_image_bytes(image_path: Path):
    # Open the image and force RGB mode so every image has 3 color channels.
    image = Image.open(image_path).convert("RGB")
    # Convert the image into a NumPy array of bytes from 0 to 255.
    array = np.array(image, dtype=np.uint8)
    # Return both forms because the GUI needs the image and the encryption needs the array.
    return image, array


# Save a NumPy byte array back to an image file on disk.
def save_image_bytes(output_path: Path, array: np.ndarray):
    # Convert the array back into a Pillow image object.
    image = Image.fromarray(array.astype(np.uint8), mode="RGB")
    # Save the image using the path chosen by the user.
    image.save(output_path)


# Make sure the output array is always stored as unsigned 8-bit values.
def normalize_uint8_array(array: np.ndarray) -> np.ndarray:
    # Return the same data but guaranteed in uint8 format.
    return np.asarray(array, dtype=np.uint8)


# Encrypt image bytes with Caesar by adding a shift to each pixel byte.
def caesar_encrypt(array: np.ndarray, shift: int) -> np.ndarray:
    # Temporarily use uint16 so addition does not overflow before the modulo.
    data = array.astype(np.uint16)
    # Add the shift and wrap values back into the 0..255 range.
    return ((data + shift) % 256).astype(np.uint8)


# Decrypt Caesar by subtracting the same shift from each byte.
def caesar_decrypt(array: np.ndarray, shift: int) -> np.ndarray:
    # Use signed integers so subtraction is safe before applying modulo.
    data = array.astype(np.int16)
    # Subtract the shift and wrap values back into the 0..255 range.
    return ((data - shift) % 256).astype(np.uint8)


# Encrypt image bytes with the Affine formula E(x) = (a*x + b) mod 256.
def affine_encrypt(array: np.ndarray, a: int, b: int) -> np.ndarray:
    # Use uint16 to avoid intermediate overflow during multiplication.
    data = array.astype(np.uint16)
    # Apply the Affine formula to every byte in the image.
    return ((a * data + b) % 256).astype(np.uint8)


# Decrypt image bytes with the inverse Affine formula.
def affine_decrypt(array: np.ndarray, a: int, b: int) -> np.ndarray:
    # Compute the modular inverse of a under modulo 256.
    a_inverse = pow(a, -1, 256)
    # Use signed integers so subtracting b stays safe.
    data = array.astype(np.int16)
    # Reverse the Affine transformation on each byte.
    return ((a_inverse * (data - b)) % 256).astype(np.uint8)


# Build a substitution box and its inverse from a seed string.
def build_sbox(seed_text: str):
    # Start with the normal byte values from 0 to 255.
    values = list(range(256))
    # Create a random generator that always gives the same shuffle for the same seed.
    seeded_random = random.Random(seed_text)
    # Shuffle the values to make a substitution mapping.
    seeded_random.shuffle(values)
    # Convert the shuffled list into a NumPy array for fast indexing.
    sbox = np.array(values, dtype=np.uint8)
    # Create an empty inverse S-Box array.
    inverse = np.zeros(256, dtype=np.uint8)
    # Fill the inverse mapping so decryption can undo the substitution.
    for index, value in enumerate(sbox):
        # If sbox[index] = value, then inverse[value] = index.
        inverse[int(value)] = index
    # Return both the forward and reverse lookup tables.
    return sbox, inverse


# Encrypt image bytes by replacing each byte through the S-Box.
def sbox_encrypt(array: np.ndarray, seed_text: str) -> np.ndarray:
    # Build the substitution box using the user's seed text.
    sbox, _ = build_sbox(seed_text)
    # Replace each byte value by indexing into the S-Box.
    return sbox[array]


# Decrypt image bytes by replacing each byte through the inverse S-Box.
def sbox_decrypt(array: np.ndarray, seed_text: str) -> np.ndarray:
    # Build the inverse substitution box using the same seed text.
    _, inverse = build_sbox(seed_text)
    # Reverse the substitution by indexing into the inverse S-Box.
    return inverse[array]


# Build a 16x16 Playfair table for all 256 byte values.
def build_playfair_square(key_text: str):
    # Convert the key string into bytes so it can work with image byte values.
    key_bytes = key_text.encode("utf-8")
    # Track which byte values were already added to the square.
    seen = set()
    # Store the final ordered byte values here before reshaping.
    ordered = []

    # Add unique bytes from the key first so the key changes the table layout.
    for value in key_bytes:
        # Only add a key byte the first time it appears.
        if value not in seen:
            # Mark the byte as already used.
            seen.add(value)
            # Put the byte into the ordered list.
            ordered.append(value)

    # After the key bytes, add every remaining byte value from 0 to 255.
    for value in range(256):
        # Skip values that were already added from the key.
        if value not in seen:
            # Add the missing byte value.
            ordered.append(value)

    # Reshape the 256 values into a 16x16 matrix.
    square = np.array(ordered, dtype=np.uint8).reshape(16, 16)
    # This dictionary will let us find the row and column of any byte quickly.
    positions = {}
    # Loop through each row of the square.
    for row in range(16):
        # Loop through each column of the square.
        for col in range(16):
            # Save the position of the byte found at this row and column.
            positions[int(square[row, col])] = (row, col)
    # Return both the square and the fast lookup dictionary.
    return square, positions


# Apply the Playfair-style rules to a flat byte array.
def playfair_transform(flat_array: np.ndarray, key_text: str, encrypt: bool) -> np.ndarray:
    # Build the Playfair matrix and the byte position lookup table.
    square, positions = build_playfair_square(key_text)
    # Make sure the data is in uint8 format.
    data = flat_array.astype(np.uint8)
    # Use +1 for encryption and -1 for decryption.
    step = 1 if encrypt else -1
    # Create an output array with the same size and type as the input data.
    output = np.empty_like(data)
    # Only process complete pairs, so if there is one final byte left alone we skip it here.
    pair_limit = len(data) - (len(data) % 2)

    # Process the image bytes two at a time.
    for index in range(0, pair_limit, 2):
        # Read the first byte of the pair.
        left = int(data[index])
        # Read the second byte of the pair.
        right = int(data[index + 1])
        # Find the row and column of the first byte in the Playfair square.
        row1, col1 = positions[left]
        # Find the row and column of the second byte in the Playfair square.
        row2, col2 = positions[right]

        # If both bytes are in the same row, shift columns left or right.
        if row1 == row2:
            # Move the first byte one step in the row.
            output[index] = square[row1, (col1 + step) % 16]
            # Move the second byte one step in the row.
            output[index + 1] = square[row2, (col2 + step) % 16]
        # If both bytes are in the same column, shift rows up or down.
        elif col1 == col2:
            # Move the first byte one step in the column.
            output[index] = square[(row1 + step) % 16, col1]
            # Move the second byte one step in the column.
            output[index + 1] = square[(row2 + step) % 16, col2]
        # Otherwise apply the rectangle swap rule.
        else:
            # Keep the first byte's row and use the second byte's column.
            output[index] = square[row1, col2]
            # Keep the second byte's row and use the first byte's column.
            output[index + 1] = square[row2, col1]

    # If the total number of bytes is odd, keep the last byte unchanged.
    if len(data) % 2 == 1:
        # Copy the last byte directly to the output.
        output[-1] = data[-1]

    # Return the transformed flat byte array.
    return output


# Encrypt the image array with the Playfair byte transformation.
def playfair_encrypt(array: np.ndarray, key_text: str) -> np.ndarray:
    # Remember the original image shape so we can rebuild it later.
    original_shape = array.shape
    # Flatten the image into a one-dimensional byte sequence.
    flat = array.reshape(-1)
    # Encrypt the flat byte sequence with the Playfair transform.
    transformed = playfair_transform(flat, key_text, encrypt=True)
    # This check is kept as a safety guard, even though the transform returns the same size.
    if transformed.size > flat.size:
        # Trim any unexpected extra values.
        transformed = transformed[: flat.size]
    # Reshape the encrypted bytes back into the original image shape.
    return transformed.reshape(original_shape).astype(np.uint8)


# Decrypt the image array with the Playfair byte transformation.
def playfair_decrypt(array: np.ndarray, key_text: str) -> np.ndarray:
    # Flatten the image into a one-dimensional byte sequence.
    flat = array.reshape(-1)
    # Decrypt the flat byte sequence with the Playfair transform.
    transformed = playfair_transform(flat, key_text, encrypt=False)
    # Reshape the decrypted bytes back into the original image shape.
    return transformed.reshape(array.shape).astype(np.uint8)


# Create the full GUI application inside this class.
class ImageCipherApp:
    # Build the app and prepare all state variables.
    def __init__(self, root: tk.Tk):
        # Store the main Tkinter window.
        self.root = root
        # Set the title shown in the top bar.
        self.root.title("Image Cipher Studio")
        # Set the starting window size.
        self.root.geometry("1100x720")

        # This will store the path of the uploaded image file.
        self.input_path: Path | None = None
        # This will store the original Pillow image object.
        self.original_image: Image.Image | None = None
        # This will store the original image as a NumPy array.
        self.original_array: np.ndarray | None = None
        # This will store the encrypted or decrypted image array.
        self.processed_array: np.ndarray | None = None
        # This stores the Tkinter preview object for the original image.
        self.preview_original = None
        # This stores the Tkinter preview object for the processed image.
        self.preview_processed = None

        # This variable stores the currently selected algorithm.
        self.algorithm_var = tk.StringVar(value=ALGORITHMS[0])
        # This variable stores whether the user chose encrypt or decrypt.
        self.mode_var = tk.StringVar(value="encrypt")
        # This variable stores the Caesar shift value as text.
        self.caesar_key_var = tk.StringVar(value="3")
        # This variable stores Affine key a as text.
        self.affine_a_var = tk.StringVar(value="5")
        # This variable stores Affine key b as text.
        self.affine_b_var = tk.StringVar(value="8")
        # This variable stores the seed text for the S-Box.
        self.sbox_seed_var = tk.StringVar(value="security-project")
        # This variable stores the Playfair key text.
        self.playfair_key_var = tk.StringVar(value="playfair-key")
        # This variable stores the status message shown at the bottom.
        self.status_var = tk.StringVar(value="Load an original or encrypted image to begin.")

        # Build all GUI widgets.
        self._build_ui()
        # Show only the key inputs for the selected algorithm.
        self._toggle_key_frames()

    # Build the complete user interface.
    def _build_ui(self):
        # Create a style controller for ttk widgets.
        style = ttk.Style()
        # If the clam theme exists, use it because it usually looks cleaner.
        if "clam" in style.theme_names():
            style.theme_use("clam")

        # Create the main outer frame with padding around everything.
        main_frame = ttk.Frame(self.root, padding=16)
        # Make the main frame fill the entire window.
        main_frame.pack(fill="both", expand=True)

        # Create a labeled box for the top controls.
        controls = ttk.LabelFrame(main_frame, text="Controls", padding=14)
        # Put the controls frame at the top and make it stretch horizontally.
        controls.pack(fill="x")

        # Create the button that lets the user upload an image.
        ttk.Button(controls, text="Upload Input Image", command=self.load_image).grid(
            row=0, column=0, padx=8, pady=8, sticky="ew"
        )

        # Add a label for the encrypt/decrypt mode.
        ttk.Label(controls, text="Mode").grid(row=0, column=1, padx=8, pady=8, sticky="w")
        # Create a combo box so the user can choose encrypt or decrypt.
        mode_box = ttk.Combobox(
            controls,
            textvariable=self.mode_var,
            values=("encrypt", "decrypt"),
            state="readonly",
            width=12,
        )
        # Place the mode combo box in the grid.
        mode_box.grid(row=0, column=2, padx=8, pady=8, sticky="ew")

        # Add a label for the algorithm chooser.
        ttk.Label(controls, text="Algorithm").grid(row=0, column=3, padx=8, pady=8, sticky="w")
        # Create a combo box with the algorithm names.
        algorithm_box = ttk.Combobox(
            controls,
            textvariable=self.algorithm_var,
            values=ALGORITHMS,
            state="readonly",
            width=18,
        )
        # Place the algorithm combo box in the grid.
        algorithm_box.grid(row=0, column=4, padx=8, pady=8, sticky="ew")
        # Whenever the user changes the algorithm, update the visible key inputs.
        algorithm_box.bind("<<ComboboxSelected>>", lambda _event: self._toggle_key_frames())

        # Add the button that runs encryption or decryption.
        ttk.Button(controls, text="Run", command=self.process_image).grid(
            row=0, column=5, padx=8, pady=8, sticky="ew"
        )
        # Add the button that saves the processed image.
        ttk.Button(controls, text="Save Output", command=self.save_output).grid(
            row=0, column=6, padx=8, pady=8, sticky="ew"
        )

        # Let the algorithm column expand when the window grows.
        controls.columnconfigure(4, weight=1)

        # Create a labeled area for the key input widgets.
        self.keys_frame = ttk.LabelFrame(main_frame, text="Keys", padding=14)
        # Put the keys area under the controls.
        self.keys_frame.pack(fill="x", pady=(14, 0))

        # Create a sub-frame for Caesar inputs.
        self.caesar_frame = ttk.Frame(self.keys_frame)
        # Add a label explaining the Caesar shift range.
        ttk.Label(self.caesar_frame, text="Shift (0-255)").grid(row=0, column=0, padx=8, pady=8, sticky="w")
        # Add the entry box for the Caesar shift.
        ttk.Entry(self.caesar_frame, textvariable=self.caesar_key_var, width=18).grid(
            row=0, column=1, padx=8, pady=8, sticky="w"
        )

        # Create a sub-frame for Affine inputs.
        self.affine_frame = ttk.Frame(self.keys_frame)
        # Add a label for Affine key a.
        ttk.Label(self.affine_frame, text="a (coprime with 256)").grid(
            row=0, column=0, padx=8, pady=8, sticky="w"
        )
        # Add the entry box for key a.
        ttk.Entry(self.affine_frame, textvariable=self.affine_a_var, width=18).grid(
            row=0, column=1, padx=8, pady=8, sticky="w"
        )
        # Add a label for Affine key b.
        ttk.Label(self.affine_frame, text="b (0-255)").grid(row=0, column=2, padx=8, pady=8, sticky="w")
        # Add the entry box for key b.
        ttk.Entry(self.affine_frame, textvariable=self.affine_b_var, width=18).grid(
            row=0, column=3, padx=8, pady=8, sticky="w"
        )

        # Create a sub-frame for S-Box inputs.
        self.sbox_frame = ttk.Frame(self.keys_frame)
        # Add a label for the S-Box seed text.
        ttk.Label(self.sbox_frame, text="Seed text").grid(row=0, column=0, padx=8, pady=8, sticky="w")
        # Add the entry box for the seed text.
        ttk.Entry(self.sbox_frame, textvariable=self.sbox_seed_var, width=42).grid(
            row=0, column=1, padx=8, pady=8, sticky="w"
        )

        # Create a sub-frame for Playfair inputs.
        self.playfair_frame = ttk.Frame(self.keys_frame)
        # Add a label for the Playfair key text.
        ttk.Label(self.playfair_frame, text="Playfair key").grid(row=0, column=0, padx=8, pady=8, sticky="w")
        # Add the entry box for the Playfair key.
        ttk.Entry(self.playfair_frame, textvariable=self.playfair_key_var, width=42).grid(
            row=0, column=1, padx=8, pady=8, sticky="w"
        )

        # Create the large area that will contain the original and output previews.
        images_frame = ttk.Frame(main_frame)
        # Make it fill the remaining window space.
        images_frame.pack(fill="both", expand=True, pady=(14, 0))

        # Create a labeled frame for the original image preview.
        self.original_panel = ttk.LabelFrame(images_frame, text="Original Image", padding=10)
        # Put the original panel on the left side.
        self.original_panel.pack(side="left", fill="both", expand=True, padx=(0, 7))

        # Create a labeled frame for the processed image preview.
        self.output_panel = ttk.LabelFrame(images_frame, text="Processed Image", padding=10)
        # Put the processed panel on the right side.
        self.output_panel.pack(side="left", fill="both", expand=True, padx=(7, 0))

        # Create the label widget that will display the original image.
        self.original_image_label = ttk.Label(self.original_panel, anchor="center")
        # Make the label fill its panel.
        self.original_image_label.pack(fill="both", expand=True)

        # Create the label widget that will display the processed image.
        self.output_image_label = ttk.Label(self.output_panel, anchor="center")
        # Make the label fill its panel.
        self.output_image_label.pack(fill="both", expand=True)

        # Create the status bar label at the bottom.
        status_bar = ttk.Label(main_frame, textvariable=self.status_var, anchor="w")
        # Make the status bar stretch across the window.
        status_bar.pack(fill="x", pady=(10, 0))

    # Show only the key frame that belongs to the selected algorithm.
    def _toggle_key_frames(self):
        # Hide every key frame first.
        for frame in (
            self.caesar_frame,
            self.affine_frame,
            self.sbox_frame,
            self.playfair_frame,
        ):
            frame.pack_forget()

        # Read the currently selected algorithm.
        algorithm = self.algorithm_var.get()
        # If Caesar is selected, show the Caesar key controls.
        if algorithm == "Caesar Cipher":
            self.caesar_frame.pack(fill="x")
        # If Affine is selected, show the Affine key controls.
        elif algorithm == "Affine Cipher":
            self.affine_frame.pack(fill="x")
        # If S-Box is selected, show the S-Box key controls.
        elif algorithm == "S-Box":
            self.sbox_frame.pack(fill="x")
        # If Playfair is selected, show the Playfair key controls.
        elif algorithm == "Playfair Cipher":
            self.playfair_frame.pack(fill="x")

    # Let the user choose an image file and load it into the app.
    def load_image(self):
        # Open a file chooser dialog filtered to common image types.
        file_path = filedialog.askopenfilename(
            title="Choose an image",
            filetypes=[
                ("Image files", "*.png *.jpg *.jpeg *.bmp *.gif"),
                ("All files", "*.*"),
            ],
        )
        # If the user canceled the dialog, stop here.
        if not file_path:
            return

        # Save the selected path as a Path object.
        self.input_path = Path(file_path)
        # Load both the Pillow image and the NumPy array version.
        self.original_image, self.original_array = load_image_bytes(self.input_path)
        # Clear any old processed result because a new image was loaded.
        self.processed_array = None
        # Show the uploaded image in the original preview area.
        self._show_preview(self.original_image, target="original")
        # Clear the output preview until the user runs an algorithm.
        self.output_image_label.configure(image="", text="")
        # Update the status bar with the file name.
        self.status_var.set(f"Loaded image: {self.input_path.name}")

    # Run the selected encryption or decryption algorithm.
    def process_image(self):
        # If no image is loaded yet, show an error message.
        if self.original_array is None:
            messagebox.showerror("No image", "Please upload an image first.")
            return

        # Read the selected algorithm name.
        algorithm = self.algorithm_var.get()
        # Read the selected mode, which is encrypt or decrypt.
        mode = self.mode_var.get()

        # Start a try block because user input can be invalid.
        try:
            # Handle Caesar processing.
            if algorithm == "Caesar Cipher":
                # Read and validate the Caesar shift.
                shift = self._read_shift()
                # Choose Caesar encrypt or decrypt based on the selected mode.
                processed = (
                    caesar_encrypt(self.original_array, shift)
                    if mode == "encrypt"
                    else caesar_decrypt(self.original_array, shift)
                )
            # Handle Affine processing.
            elif algorithm == "Affine Cipher":
                # Read and validate the Affine keys.
                a, b = self._read_affine_keys()
                # Choose Affine encrypt or decrypt based on the selected mode.
                processed = (
                    affine_encrypt(self.original_array, a, b)
                    if mode == "encrypt"
                    else affine_decrypt(self.original_array, a, b)
                )
            # Handle S-Box processing.
            elif algorithm == "S-Box":
                # Read and validate the seed text.
                seed_text = self._read_seed_text()
                # Choose S-Box encrypt or decrypt based on the selected mode.
                processed = (
                    sbox_encrypt(self.original_array, seed_text)
                    if mode == "encrypt"
                    else sbox_decrypt(self.original_array, seed_text)
                )
            # Handle Playfair processing.
            elif algorithm == "Playfair Cipher":
                # Read and validate the Playfair key.
                key_text = self._read_playfair_key()
                # Choose Playfair encrypt or decrypt based on the selected mode.
                processed = (
                    playfair_encrypt(self.original_array, key_text)
                    if mode == "encrypt"
                    else playfair_decrypt(self.original_array, key_text)
                )
            # If some unexpected algorithm name appears, stop with an error.
            else:
                raise ValueError("Unsupported algorithm selected.")
        # Catch validation errors and show them in a popup box.
        except ValueError as error:
            messagebox.showerror("Invalid input", str(error))
            return

        # Normalize the result so it is definitely a uint8 image array.
        self.processed_array = normalize_uint8_array(processed)
        # Convert the processed array into a Pillow image for previewing.
        processed_image = Image.fromarray(self.processed_array, mode="RGB")
        # Show the processed image in the output preview area.
        self._show_preview(processed_image, target="processed")
        # Choose the correct status word depending on the selected mode.
        action_word = "Encryption" if mode == "encrypt" else "Decryption"
        # Show a success message in the status bar.
        self.status_var.set(f"{action_word} finished with {algorithm}.")

    # Save the current processed image to disk.
    def save_output(self):
        # If there is no processed result yet, show an error.
        if self.processed_array is None:
            messagebox.showerror("No output", "Run encryption or decryption before saving.")
            return

        # Set PNG as the default extension because it is common and lossless.
        default_extension = ".png"
        # Open a save file dialog so the user can choose where to store the image.
        file_path = filedialog.asksaveasfilename(
            title="Save output image",
            defaultextension=default_extension,
            filetypes=[
                ("PNG image", "*.png"),
                ("JPEG image", "*.jpg"),
                ("Bitmap image", "*.bmp"),
            ],
        )
        # If the user canceled the save dialog, stop here.
        if not file_path:
            return

        # Save the processed image array to the chosen file path.
        save_image_bytes(Path(file_path), self.processed_array)
        # Update the status bar to confirm the save.
        self.status_var.set(f"Saved output image to {Path(file_path).name}")

    # Resize an image for preview and show it in the correct panel.
    def _show_preview(self, image: Image.Image, target: str):
        # Resize the image to fit inside 480x480 without changing the aspect ratio.
        preview = ImageOps.contain(image.copy(), (480, 480))
        # Convert the Pillow preview image into a Tkinter image object.
        tk_image = ImageTk.PhotoImage(preview)
        # If the target is the original panel, update the original preview.
        if target == "original":
            # Store a reference so Tkinter does not garbage-collect the image.
            self.preview_original = tk_image
            # Put the image into the original preview label.
            self.original_image_label.configure(image=self.preview_original)
        # Otherwise update the processed preview.
        else:
            # Store a reference so Tkinter does not garbage-collect the image.
            self.preview_processed = tk_image
            # Put the image into the processed preview label.
            self.output_image_label.configure(image=self.preview_processed)

    # Read and validate the Caesar shift entry.
    def _read_shift(self) -> int:
        # Try converting the text entry to an integer.
        try:
            shift = int(self.caesar_key_var.get())
        # If conversion fails, raise a clear error message.
        except ValueError as error:
            raise ValueError("Shift must be an integer.") from error

        # Make sure the shift stays in the byte range.
        if not 0 <= shift <= 255:
            raise ValueError("Shift must be between 0 and 255.")
        # Return the valid shift.
        return shift

    # Read and validate the Affine keys.
    def _read_affine_keys(self):
        # Try converting both text entries to integers.
        try:
            a = int(self.affine_a_var.get())
            b = int(self.affine_b_var.get())
        # If either conversion fails, raise a clear error message.
        except ValueError as error:
            raise ValueError("Affine keys must be integers.") from error

        # Key a must be coprime with 256 or it will not have a modular inverse.
        if math.gcd(a, 256) != 1:
            raise ValueError("Affine key 'a' must be coprime with 256.")
        # Key b must stay in the byte range.
        if not 0 <= b <= 255:
            raise ValueError("Affine key 'b' must be between 0 and 255.")
        # Return the validated Affine keys.
        return a, b

    # Read and validate the S-Box seed text.
    def _read_seed_text(self) -> str:
        # Remove spaces at the beginning and end.
        seed_text = self.sbox_seed_var.get().strip()
        # Prevent an empty seed because that makes the key unclear for the user.
        if not seed_text:
            raise ValueError("Seed text cannot be empty.")
        # Return the validated seed text.
        return seed_text

    # Read and validate the Playfair key text.
    def _read_playfair_key(self) -> str:
        # Remove spaces at the beginning and end.
        key_text = self.playfair_key_var.get().strip()
        # Prevent an empty key because Playfair needs a key to build the square.
        if not key_text:
            raise ValueError("Playfair key cannot be empty.")
        # Return the validated key.
        return key_text


# Start the application from here.
def main():
    # Create the main Tkinter window.
    root = tk.Tk()
    # Build the app inside that window.
    app = ImageCipherApp(root)
    # Keep the window open and responding to user actions.
    root.mainloop()


# Run main() only when this file is executed directly.
if __name__ == "__main__":
    # Launch the GUI application.
    main()
